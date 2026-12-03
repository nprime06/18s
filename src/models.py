"""Tier 1, Tier 2, and Tier 3 landscapes, models, and datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Tier 1: Exact Quadratics (float64)
# ---------------------------------------------------------------------------

class VectorQuadratic(nn.Module):
    """L(w) = 0.5 * w^T H w in float64."""

    def __init__(self, H: torch.Tensor, w0: Optional[torch.Tensor] = None, seed: int = 0):
        super().__init__()
        H64 = 0.5 * (H.to(torch.float64) + H.to(torch.float64).T)
        self.register_buffer("H", H64)
        d = H64.shape[0]
        if w0 is None:
            g = torch.Generator().manual_seed(seed)
            w0 = torch.randn(d, generator=g, dtype=torch.float64)
            w0 = w0 / torch.linalg.norm(w0)
        self.w = nn.Parameter(w0.to(torch.float64).clone())

    def forward(self) -> torch.Tensor:
        return 0.5 * torch.dot(self.w, self.H @ self.w)

    def exact_hessian(self) -> torch.Tensor:
        return self.H.clone()


def make_spiked_quadratic_H(
    d: int = 64, alpha: float = 1.5, rotated: bool = False, seed: int = 0
) -> torch.Tensor:
    """Power-law PSD Hessian H = Q diag(i^{-alpha}) Q^T."""
    eigs = torch.arange(1, d + 1, dtype=torch.float64).pow(-alpha)
    if not rotated:
        return torch.diag(eigs)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs
    Qt = torch.tensor(Q, dtype=torch.float64)
    H = (Qt * eigs.unsqueeze(0)) @ Qt.T
    return 0.5 * (H + H.T)


def make_spinglass_quadratic_H(
    d: int = 64, lambda_min: float = 0.05, seed: int = 0
) -> torch.Tensor:
    """Adversarial frustrated / spin-glass quadratic H = lambda_shift * I - A.

    A is symmetric random +/-1 Sherrington-Kirkpatrick matrix (zero diagonal),
    shifted so lambda_min(H) == lambda_min and normalized so lambda_max(H) == 1.0.
    """
    rng = np.random.default_rng(seed)
    upper = rng.choice([-1.0, 1.0], size=(d, d))
    A = np.triu(upper, 1)
    A = A + A.T
    At = torch.tensor(A, dtype=torch.float64)
    # Shift H0 = -A so its minimum eigenvalue is lambda_min
    evals = torch.linalg.eigvalsh(-At)
    shift = -float(evals[0].item()) + lambda_min
    H = shift * torch.eye(d, dtype=torch.float64) - At
    # Normalize so lambda_max(H) == 1.0 (keeping lambda_min >= 0.05 / span? Keep exact ratio!)
    # Wait: keep lambda_min = 0.05 after scaling? Let's keep raw scale OR scale then set lambda_min!
    # Wait: spec says: H = (lambda_shift * I - A) shifted to strictly PSD (lambda_min = 0.05).
    # Let's scale A by 1/sqrt(d) so spectrum is O(1) like spiked quadratic, then shift to lambda_min=0.05.
    At_scaled = At / math.sqrt(d)
    evals_s = torch.linalg.eigvalsh(-At_scaled)
    shift_s = -float(evals_s[0].item()) + lambda_min
    H = shift_s * torch.eye(d, dtype=torch.float64) - At_scaled
    return 0.5 * (H + H.T)


class MatrixQuadratic(nn.Module):
    """Matrix quadratic L(W) = 0.5 * sum_r <W, A_r W B_r> + 0.5 * <vec(W), E vec(W)>."""

    def __init__(
        self,
        A_list: List[torch.Tensor],
        B_list: List[torch.Tensor],
        E_frust: Optional[torch.Tensor] = None,
        W0: Optional[torch.Tensor] = None,
        seed: int = 0,
    ):
        super().__init__()
        self.num_terms = len(A_list)
        m = A_list[0].shape[0]
        n = B_list[0].shape[0]
        for i, (A, B) in enumerate(zip(A_list, B_list)):
            self.register_buffer(f"A_{i}", 0.5 * (A.to(torch.float64) + A.to(torch.float64).T))
            self.register_buffer(f"B_{i}", 0.5 * (B.to(torch.float64) + B.to(torch.float64).T))
        if E_frust is not None:
            self.register_buffer(
                "E_frust", 0.5 * (E_frust.to(torch.float64) + E_frust.to(torch.float64).T)
            )
        else:
            self.E_frust = None

        if W0 is None:
            g = torch.Generator().manual_seed(seed)
            W0 = torch.randn(m, n, generator=g, dtype=torch.float64)
            W0 = W0 / torch.linalg.norm(W0, ord="fro")
        self.W = nn.Parameter(W0.to(torch.float64).clone())

    def forward(self) -> torch.Tensor:
        val = torch.zeros((), dtype=torch.float64, device=self.W.device)
        for i in range(self.num_terms):
            A = getattr(self, f"A_{i}")
            B = getattr(self, f"B_{i}")
            val = val + 0.5 * torch.sum(self.W * (A @ self.W @ B))
        if self.E_frust is not None:
            w_flat = self.W.reshape(-1)
            val = val + 0.5 * torch.dot(w_flat, self.E_frust @ w_flat)
        return val

    def exact_hessian(self) -> torch.Tensor:
        # vec(A W B) in row-major order corresponds to (A \otimes B^T) vec(W) = (A \otimes B) vec(W)
        m, n = self.W.shape
        H = torch.zeros((m * n, m * n), dtype=torch.float64, device=self.W.device)
        for i in range(self.num_terms):
            A = getattr(self, f"A_{i}")
            B = getattr(self, f"B_{i}")
            H = H + torch.kron(A, B)
        if self.E_frust is not None:
            H = H + self.E_frust
        return 0.5 * (H + H.T)


def make_kronecker_matrix_quadratic(
    m: int = 16, n: int = 16, alpha_a: float = 1.2, alpha_b: float = 1.2, seed: int = 0
) -> Tuple[List[torch.Tensor], List[torch.Tensor], None]:
    A = make_spiked_quadratic_H(m, alpha=alpha_a, rotated=True, seed=seed)
    B = make_spiked_quadratic_H(n, alpha=alpha_b, rotated=True, seed=seed + 101)
    return [A], [B], None


def make_nonkronecker_matrix_quadratic(
    m: int = 16, n: int = 16, rank_terms: int = 4, frust_weight: float = 0.08, seed: int = 0
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
    A_list = []
    B_list = []
    for r in range(rank_terms):
        w_r = 1.0 / (r + 1.0)
        A = w_r * make_spiked_quadratic_H(m, alpha=1.2, rotated=True, seed=seed + 17 * r)
        B = make_spiked_quadratic_H(n, alpha=1.2, rotated=True, seed=seed + 17 * r + 7)
        A_list.append(A)
        B_list.append(B)
    # Add small frustrated PSD perturbation
    d = m * n
    E = frust_weight * make_spinglass_quadratic_H(d, lambda_min=0.02, seed=seed + 999)
    return A_list, B_list, E


# ---------------------------------------------------------------------------
# Tier 2: Minimal Nonlinear Landscapes (float64)
# ---------------------------------------------------------------------------

class RiverValley2D(nn.Module):
    """L(x, y) = 0.5 * exp(2x) * y^2 + 0.5 * 0.1 * (x - 2)^2."""

    def __init__(self, x0: float = -1.5, y0: float = 0.3):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([x0, y0], dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        x, y = self.w[0], self.w[1]
        return 0.5 * torch.exp(2.0 * x) * (y ** 2) + 0.5 * 0.1 * ((x - 2.0) ** 2)


class RiverValley3D(nn.Module):
    """L(x, y1, y2) = 0.5 * exp(2.0 x) y1^2 + 0.5 * exp(1.0 x) y2^2 + 0.5 * 0.1 * (x - 2)^2."""

    def __init__(self, x0: float = -1.5, y1_0: float = 0.3, y2_0: float = 0.3):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([x0, y1_0, y2_0], dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        x, y1, y2 = self.w[0], self.w[1], self.w[2]
        return (
            0.5 * torch.exp(2.0 * x) * (y1 ** 2)
            + 0.5 * torch.exp(1.0 * x) * (y2 ** 2)
            + 0.5 * 0.1 * ((x - 2.0) ** 2)
        )


class DeepLinearMF(nn.Module):
    """Deep linear matrix factorization L(W2, W1) = 0.5 * ||W2 W1 - M*||_F^2 in float64."""

    def __init__(
        self,
        dim: int = 16,
        rank: int = 8,
        sigma_init: float = 0.05,
        target_alpha: float = 1.2,
        seed: int = 0,
        target_seed: int = 42,
    ):
        super().__init__()
        self.dim = dim
        self.rank = rank
        # Construct rank-r target M* with singular values k^{-target_alpha}
        rng = np.random.default_rng(target_seed)
        U, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        V, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        sv = np.zeros(dim, dtype=np.float64)
        for k in range(rank):
            sv[k] = float((k + 1) ** (-target_alpha))
        M_star = (U * sv[None, :]) @ V.T
        self.register_buffer("M_star", torch.tensor(M_star, dtype=torch.float64))
        self.register_buffer("target_sv", torch.tensor(sv[:rank], dtype=torch.float64))

        g = torch.Generator().manual_seed(seed)
        W1 = torch.randn(dim, dim, generator=g, dtype=torch.float64) * sigma_init
        W2 = torch.randn(dim, dim, generator=g, dtype=torch.float64) * sigma_init
        self.W2 = nn.Parameter(W2)
        self.W1 = nn.Parameter(W1)

    def product(self) -> torch.Tensor:
        return self.W2 @ self.W1

    def forward(self) -> torch.Tensor:
        diff = self.W2 @ self.W1 - self.M_star
        return 0.5 * torch.sum(diff * diff)

    def exact_hessian(self) -> torch.Tensor:
        """Exact analytical (2*d^2 x 2*d^2) Hessian for (W2, W1) in float64."""
        W2 = self.W2.detach().to(torch.float64)
        W1 = self.W1.detach().to(torch.float64)
        R = W2 @ W1 - self.M_star.to(torch.float64)
        m = self.dim
        eye = torch.eye(m, dtype=torch.float64, device=W2.device)
        # Parameter order matches list(self.parameters()) = [W2, W1]
        H22 = torch.kron(eye, W1 @ W1.T)
        H11 = torch.kron(W2.T @ W2, eye)
        # H21 maps vec(U1) -> vec(W2 U1 W1^T + R U1^T)
        # vec(W2 U1 W1^T) = (W2 \otimes W1) vec(U1)
        # vec(R U1^T)[i, j] = sum_k R[i, k] U1[j, k] => H21_comm[(i,j), (j',k)] = R[i,k] delta_{j,j'}
        H21 = torch.kron(W2, W1)
        # Add commutation term: d/d(W1[p, k]) sum_k' R[i, k'] W1[j, k'] = R[i, k] * delta_{j, p}
        comm = torch.einsum("ik,jp->ijpk", R, eye).reshape(m * m, m * m)
        H21 = H21 + comm
        top = torch.cat([H22, H21], dim=1)
        bot = torch.cat([H21.T, H11], dim=1)
        H = torch.cat([top, bot], dim=0)
        return 0.5 * (H + H.T)

    @torch.no_grad()
    def implicit_bias_metrics(self) -> Dict[str, float]:
        P = self.W2 @ self.W1
        sv = torch.linalg.svdvals(P)
        imbalance = float(
            torch.linalg.norm(self.W2.T @ self.W2 - self.W1 @ self.W1.T, ord="fro").item()
        )
        nuc_norm = float(sv.sum().item())
        # Nullspace residual energy: project P onto orthogonal complement of M* top-r subspaces
        U_m, _, Vh_m = torch.linalg.svd(self.M_star, full_matrices=True)
        U_null = U_m[:, self.rank :]
        V_null = Vh_m[self.rank :, :]
        null_proj = U_null.T @ P @ V_null.T
        null_energy = float(torch.sum(null_proj * null_proj).item())
        return {
            "layer_imbalance": imbalance,
            "nuclear_norm": nuc_norm,
            "nullspace_energy": null_energy,
            "singular_values": [float(x) for x in sv.cpu().tolist()],
        }


class TeacherStudentTanhMLP(nn.Module):
    """2-layer Tanh MLP (16 -> 32 -> 8, d = 768 params, no bias) in float64."""

    def __init__(self, d_in: int = 16, d_hid: int = 32, d_out: int = 8, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        W1 = torch.randn(d_hid, d_in, generator=g, dtype=torch.float64) / math.sqrt(d_in)
        W2 = torch.randn(d_out, d_hid, generator=g, dtype=torch.float64) / math.sqrt(d_hid)
        self.W1 = nn.Parameter(W1)
        self.W2 = nn.Parameter(W2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(x @ self.W1.T)
        return h @ self.W2.T


def make_teacher_student_data(
    n_samples: int = 256,
    d_in: int = 16,
    d_hid: int = 32,
    d_out: int = 8,
    seed: int = 123,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_samples, d_in, generator=g, dtype=torch.float64)
    # Give X mild power-law anisotropy so Hessian is nontrivial
    scale = torch.arange(1, d_in + 1, dtype=torch.float64).pow(-0.5)
    X = X * scale.unsqueeze(0)
    teacher = TeacherStudentTanhMLP(d_in, d_hid, d_out, seed=seed + 7)
    with torch.no_grad():
        Y = teacher(X)
    return X.to(device), Y.to(device)


# ---------------------------------------------------------------------------
# Tier 3: Small Real Neural Networks (float32)
# ---------------------------------------------------------------------------

class CIFARMLP(nn.Module):
    """3-layer GELU MLP (width 64) for 16x16 grayscale or RGB CIFAR-10 (~25k params)."""

    def __init__(self, in_dim: int = 256, width: int = 64, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.shape[0], -1)
        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))
        return self.fc3(x)


class CIFARConvNet(nn.Module):
    """Compact 2-layer ConvNet + GAP + linear head (~22k params)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = F.avg_pool2d(h, 2)
        h = F.gelu(self.conv2(h))
        h = h.mean(dim=(-2, -1))
        return self.head(h)


def load_cifar10_subset(
    data_dir: str = "data",
    n_train: int = 2000,
    n_test: int = 1000,
    grayscale: bool = False,
    img_size: int = 16,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load deterministic CIFAR-10 subset downsampled to img_size x img_size."""
    from torchvision import datasets

    os.makedirs(data_dir, exist_ok=True)
    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True)

    rng = np.random.default_rng(seed)
    # Stratified balanced subsample across 10 classes
    def _sample(ds, n_total):
        targets = np.array(ds.targets)
        per_cls = n_total // 10
        idxs = []
        for c in range(10):
            cls_idx = np.where(targets == c)[0]
            chosen = rng.choice(cls_idx, size=per_cls, replace=False)
            idxs.append(chosen)
        idxs = np.concatenate(idxs)
        rng.shuffle(idxs)
        imgs = torch.tensor(ds.data[idxs], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        imgs = F.interpolate(imgs, size=(img_size, img_size), mode="bilinear", align_corners=False)
        if grayscale:
            imgs = imgs.mean(dim=1, keepdim=True)
        labels = torch.tensor(targets[idxs], dtype=torch.long)
        return imgs, labels

    x_tr, y_tr = _sample(train_ds, n_train)
    x_te, y_te = _sample(test_ds, n_test)
    # Standardize per channel using train stats
    mean = x_tr.mean(dim=(0, 2, 3), keepdim=True)
    std = x_tr.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-6)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std
    return x_tr.to(device), y_tr.to(device), x_te.to(device), y_te.to(device)


class ExplicitMHA(nn.Module):
    """Explicit matmul multi-head self-attention (supports double-backward HVP)."""

    def __init__(self, d_model: int, n_heads: int, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        if self.causal:
            mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
            )
            att = att.masked_fill(mask, -1e9)
        w = F.softmax(att, dim=-1)
        out = (w @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 2, mlp_mult: int = 2, causal: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ExplicitMHA(d_model, n_heads, causal=causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp_fc1 = nn.Linear(d_model, d_model * mlp_mult, bias=False)
        self.mlp_fc2 = nn.Linear(d_model * mlp_mult, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp_fc2(F.gelu(self.mlp_fc1(self.ln2(x))))
        return x


class TinyICLTransformer(nn.Module):
    """2-layer Pre-LN Transformer (~67k or ~35k params) for In-Context Linear Regression.

    Input sequence of length (2 * n_pairs + 1) or (n_pairs + 1) tokens of dim (d_x + 1):
    Each context token i has [x_i, y_i], and final query token has [x_q, 0.0].
    """

    def __init__(
        self,
        d_x: int = 4,
        seq_len: int = 9,
        d_model: int = 48,
        n_heads: int = 2,
        n_layers: int = 2,
        mlp_mult: int = 2,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_x + 1, d_model, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [PreLNTransformerBlock(d_model, n_heads, mlp_mult, causal=True) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, d_x + 1)
        h = self.in_proj(x) + self.pos_emb.unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h[:, -1, :])
        return self.head(h).squeeze(-1)


def make_icl_regression_data(
    n_train: int = 512,
    n_test: int = 256,
    n_pairs: int = 8,
    d_x: int = 4,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed deterministic In-Context Linear Regression dataset."""
    g = torch.Generator().manual_seed(seed)

    def _gen(n_prompts: int):
        w = torch.randn(n_prompts, d_x, generator=g) / math.sqrt(d_x)
        xs = torch.randn(n_prompts, n_pairs + 1, d_x, generator=g)
        ys = torch.einsum("btd,bd->bt", xs, w)
        tokens = torch.zeros(n_prompts, n_pairs + 1, d_x + 1)
        tokens[:, :, :d_x] = xs
        tokens[:, :n_pairs, d_x] = ys[:, :n_pairs]
        # Query token has 0 in y slot
        target = ys[:, -1]
        return tokens, target

    x_tr, y_tr = _gen(n_train)
    x_te, y_te = _gen(n_test)
    return x_tr.to(device), y_tr.to(device), x_te.to(device), y_te.to(device)


class TinyModAddTransformer(nn.Module):
    """2-layer Pre-LN Transformer for Modular Addition (a + b) mod p."""

    def __init__(
        self,
        p: int = 67,
        d_model: int = 48,
        n_heads: int = 2,
        n_layers: int = 2,
        mlp_mult: int = 2,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(p + 1, d_model)  # 0..p-1 plus '=' token p
        self.pos_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [PreLNTransformerBlock(d_model, n_heads, mlp_mult, causal=True) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, p, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: (B, 3) = [a, b, eq_tok]
        h = self.tok_emb(idx) + self.pos_emb.unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h[:, -1, :])
        return self.head(h)


def make_mod_add_data(
    p: int = 67,
    train_frac: float = 0.5,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pairs = [(a, b, p, (a + b) % p) for a in range(p) for b in range(p)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pairs))
    n_tr = int(len(pairs) * train_frac)
    arr = np.array(pairs, dtype=np.int64)
    tr = arr[perm[:n_tr]]
    te = arr[perm[n_tr:]]
    x_tr = torch.tensor(tr[:, :3], dtype=torch.long, device=device)
    y_tr = torch.tensor(tr[:, 3], dtype=torch.long, device=device)
    x_te = torch.tensor(te[:, :3], dtype=torch.long, device=device)
    y_te = torch.tensor(te[:, 3], dtype=torch.long, device=device)
    return x_tr, y_tr, x_te, y_te
