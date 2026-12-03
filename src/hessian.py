"""Exact full Hessian, matrix-free HVP, and float64 Lanczos tridiagonalization."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple
import torch


def flatten_tensors(tensors: Sequence[torch.Tensor], dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    parts = [t.reshape(-1).to(dtype) if dtype is not None else t.reshape(-1) for t in tensors]
    return torch.cat(parts)


def unflatten_like(vec: torch.Tensor, like: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    offset = 0
    for ref in like:
        n = ref.numel()
        out.append(vec[offset : offset + n].reshape(ref.shape).to(dtype=ref.dtype, device=ref.device))
        offset += n
    return out


def compute_exact_hessian(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    """Compute exact full Hessian matrix in float64 using autograd."""
    params = list(params)
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g_flat = torch.cat([g.reshape(-1) for g in grads])
    d = g_flat.numel()
    rows = []
    for i in range(d):
        row_grads = torch.autograd.grad(
            g_flat[i], params, retain_graph=(i < d - 1), allow_unused=True
        )
        row = torch.cat(
            [
                rg.reshape(-1) if rg is not None else torch.zeros_like(p).reshape(-1)
                for rg, p in zip(row_grads, params)
            ]
        )
        rows.append(row.detach().to(torch.float64))
    H = torch.stack(rows, dim=0)
    return 0.5 * (H + H.T)


class HVPOperator:
    """Caches first-order backward graph so multiple HVPs run quickly and cleanly."""

    def __init__(
        self,
        loss_fn: Callable[[], torch.Tensor],
        params: Sequence[torch.nn.Parameter],
    ):
        self.params = list(params)
        self.device = self.params[0].device
        self.param_dtype = self.params[0].dtype
        self.dim = sum(p.numel() for p in self.params)
        self.loss = loss_fn()
        self.grads = torch.autograd.grad(self.loss, self.params, create_graph=True)

    def hvp_list(self, vecs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Compute H[v] for list of tensors matching self.params, returning float64 tensors."""
        v_cast = [v.to(dtype=p.dtype, device=p.device) for v, p in zip(vecs, self.params)]
        hv = torch.autograd.grad(
            self.grads,
            self.params,
            grad_outputs=v_cast,
            retain_graph=True,
            allow_unused=True,
        )
        return [
            (h.detach().to(torch.float64) if h is not None else torch.zeros_like(p, dtype=torch.float64))
            for h, p in zip(hv, self.params)
        ]

    def hvp_flat(self, v_flat: torch.Tensor) -> torch.Tensor:
        """Compute H @ v_flat returning float64 1D tensor on self.device."""
        v_list = unflatten_like(v_flat.to(device=self.device), self.params)
        hv_list = self.hvp_list(v_list)
        return flatten_tensors(hv_list, dtype=torch.float64)

    def close(self) -> None:
        self.grads = ()
        self.loss = None


def compute_hvp(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.nn.Parameter],
    vecs: Sequence[torch.Tensor],
) -> List[torch.Tensor]:
    """One-shot matrix-free HVP returning float64 tensors."""
    op = HVPOperator(loss_fn, params)
    try:
        return op.hvp_list(vecs)
    finally:
        op.close()


def lanczos_top_k(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    k: int = 20,
    num_iters: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    return_evecs: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Lanczos tridiagonalization with full reorthogonalization in float64.

    Returns top-k eigenvalues in descending order (by algebraic value, i.e., largest first),
    and optionally the corresponding orthonormal eigenvectors (dim, k).
    """
    k_eff = min(k, dim)
    if num_iters is None:
        num_iters = min(dim, max(2 * k_eff + 10, 40))
    else:
        num_iters = min(dim, max(num_iters, k_eff))

    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(dim, generator=g, dtype=torch.float64).to(device)
    q = q / torch.linalg.norm(q)

    Q = torch.zeros((num_iters, dim), dtype=torch.float64, device=device)
    alphas = torch.zeros(num_iters, dtype=torch.float64, device=device)
    betas = torch.zeros(max(num_iters - 1, 1), dtype=torch.float64, device=device)

    actual_iters = 0
    for j in range(num_iters):
        Q[j] = q
        w = matvec(q).to(dtype=torch.float64, device=device)
        if j > 0:
            w = w - betas[j - 1] * Q[j - 1]
        alpha = torch.dot(q, w)
        alphas[j] = alpha
        w = w - alpha * q

        # Full double reorthogonalization in float64 to eliminate ghost eigenvalues
        for _ in range(2):
            proj = Q[: j + 1] @ w
            w = w - proj @ Q[: j + 1]

        actual_iters = j + 1
        if j < num_iters - 1:
            beta = torch.linalg.norm(w)
            if float(beta.item()) < 1e-12:
                # Invariant subspace reached; restart with random orthogonal vector if needed
                r = torch.randn(dim, generator=g, dtype=torch.float64).to(device)
                for _ in range(2):
                    proj = Q[: j + 1] @ r
                    r = r - proj @ Q[: j + 1]
                rn = torch.linalg.norm(r)
                if float(rn.item()) < 1e-12:
                    break
                betas[j] = 0.0
                q = r / rn
            else:
                betas[j] = beta
                q = w / beta

    m = actual_iters
    T = torch.diag(alphas[:m])
    if m > 1:
        off = torch.diag(betas[: m - 1], diagonal=1)
        T = T + off + off.T

    evals, evecs_T = torch.linalg.eigh(T.cpu())
    # Descending order
    evals = torch.flip(evals, dims=[0])
    evecs_T = torch.flip(evecs_T, dims=[1])
    top_evals = evals[:k_eff]

    if not return_evecs:
        return top_evals, None

    top_evecs = (Q[:m].T @ evecs_T[:, :k_eff].to(device))
    return top_evals, top_evecs
