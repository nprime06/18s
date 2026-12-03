"""Central Flow ODE solvers for GD, RMSProp, and One-Sided Shampoo (Left).

Implements the coupled Central Flow differential-algebraic system in float64:
  Smooth regime (lambda_max(H_tilde) < 2 / eta): sigma^2(t) = 0
  Edge regime   (lambda_max(H_tilde) >= 2 / eta):
      dW/dt = -eta P^{-1}(G) - 0.5 * eta * sigma^2 * P^{-1}(grad_W <U_max, H[U_max]>)
      dL/dt = alpha(t) * (G G^T + sigma^2 * (dG)(dG)^T - L)       [1-sided Shampoo]
      dv/dt = alpha(t) * (G^2   + sigma^2 * (dG)^2     - v)       [RMSProp]
where U_max = P^{-1/2}(V_max), dG = H[U_max], and sigma^2(t) enforces
d/dt lambda_max(H_tilde) = -gamma * (lambda_max(H_tilde) - 2 / eta).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import torch

from .hessian import compute_exact_hessian, flatten_tensors, unflatten_like
from .optimizers import _sym_matrix_power, _to_2d


@dataclass
class CentralFlowResult:
    times: List[float] = field(default_factory=list)
    losses: List[float] = field(default_factory=list)
    lambda_max_precond: List[float] = field(default_factory=list)
    lambda_max_raw: List[float] = field(default_factory=list)
    sigma2: List[float] = field(default_factory=list)
    params_history: Dict[int, torch.Tensor] = field(default_factory=dict)
    stiff_events: List[Dict[str, object]] = field(default_factory=list)
    status: str = "ok"
    error_message: str = ""


def _build_precond_blocks(
    mode: str,
    params: Sequence[torch.Tensor],
    precond_state: List[Optional[torch.Tensor]],
    eps: float,
) -> List[Dict[str, torch.Tensor]]:
    """Build per-parameter P^{-1} and P^{-1/2} operators in float64."""
    ops = []
    for p, st in zip(params, precond_state):
        if mode == "gd":
            ops.append({"kind": "identity"})
        elif mode == "rmsprop":
            assert st is not None
            v_clamped = torch.clamp(st, min=0.0)
            inv = 1.0 / (torch.sqrt(v_clamped) + eps)
            ops.append({"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)})
        elif mode == "shampoo_1s_left":
            assert st is not None
            if p.ndim >= 2:
                L_sym = 0.5 * (st + st.T)
                L_inv = _sym_matrix_power(L_sym, -0.5, eps)
                L_inv_sqrt = _sym_matrix_power(L_sym, -0.25, eps)
                ops.append({"kind": "left", "L_inv": L_inv, "L_inv_sqrt": L_inv_sqrt})
            else:
                v_clamped = torch.clamp(st, min=0.0)
                inv = 1.0 / (torch.sqrt(v_clamped) + eps)
                ops.append({"kind": "diag", "inv": inv, "inv_sqrt": torch.sqrt(inv)})
        else:
            raise ValueError(f"Unsupported Central Flow mode: {mode}")
    return ops


def _apply_ops(
    ops: List[Dict[str, torch.Tensor]],
    vecs: Sequence[torch.Tensor],
    half: bool,
) -> List[torch.Tensor]:
    out = []
    for op, v in zip(ops, vecs):
        v64 = v.to(torch.float64)
        kind = op["kind"]
        if kind == "identity":
            out.append(v64)
        elif kind == "diag":
            d = op["inv_sqrt"] if half else op["inv"]
            out.append(v64 * d)
        elif kind == "left":
            mat, orig = _to_2d(v64)
            M = op["L_inv_sqrt"] if half else op["L_inv"]
            out.append((M @ mat).reshape(orig))
        else:
            raise ValueError(kind)
    return out


def _assemble_P_half_matrix(
    ops: List[Dict[str, torch.Tensor]],
    params: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Assemble full block-diagonal P^{-1/2} matrix in float64 efficiently."""
    blocks = []
    for op, p in zip(ops, params):
        n = p.numel()
        kind = op["kind"]
        if kind == "identity":
            blocks.append(torch.eye(n, dtype=torch.float64, device=p.device))
        elif kind == "diag":
            blocks.append(torch.diag(op["inv_sqrt"].reshape(-1)))
        elif kind == "left":
            mat, _ = _to_2d(p)
            m, k = mat.shape
            eye_k = torch.eye(k, dtype=torch.float64, device=p.device)
            blocks.append(torch.kron(op["L_inv_sqrt"], eye_k))
        else:
            raise ValueError(kind)
    return torch.block_diag(*blocks)


def _eval_loss_grad_hessian(
    loss_from_params: Callable[[List[torch.Tensor]], torch.Tensor],
    params: List[torch.Tensor],
    exact_hessian_fn: Optional[Callable[[List[torch.Tensor]], torch.Tensor]] = None,
) -> Tuple[float, List[torch.Tensor], torch.Tensor]:
    p_req = [p.detach().clone().to(torch.float64).requires_grad_(True) for p in params]
    loss = loss_from_params(p_req)
    grads = list(torch.autograd.grad(loss, p_req, create_graph=False))
    grads = [g.detach().to(torch.float64) for g in grads]
    if exact_hessian_fn is not None:
        H = exact_hessian_fn(params).detach().to(torch.float64)
    else:
        # Compute exact Hessian via autograd on fresh parameter copies
        p_h = [torch.nn.Parameter(p.detach().clone().to(torch.float64)) for p in params]
        H = compute_exact_hessian(lambda: loss_from_params(p_h), p_h)
    return float(loss.detach().item()), grads, H


def _grad_of_quad_form(
    loss_from_params: Callable[[List[torch.Tensor]], torch.Tensor],
    params: List[torch.Tensor],
    u_vecs: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Exact third-order drift vector grad_W <U, H(W)[U]> with U held fixed/detached."""
    p_req = [p.detach().clone().to(torch.float64).requires_grad_(True) for p in params]
    u_det = [u.detach().to(torch.float64) for u in u_vecs]
    loss = loss_from_params(p_req)
    grads = torch.autograd.grad(loss, p_req, create_graph=True)
    g_dot_u = sum(torch.sum(g * u) for g, u in zip(grads, u_det))
    hu = torch.autograd.grad(g_dot_u, p_req, create_graph=True)
    u_h_u = sum(torch.sum(h * u) for h, u in zip(hu, u_det))
    drift = torch.autograd.grad(u_h_u, p_req, create_graph=False)
    return [d.detach().to(torch.float64) for d in drift]


def _top_eig_precond(
    H: torch.Tensor,
    ops: List[Dict[str, torch.Tensor]],
    params: Sequence[torch.Tensor],
    v_warm: Optional[torch.Tensor] = None,
) -> Tuple[float, torch.Tensor]:
    """Exact top eigenvalue and unit eigenvector of P^{-1/2} H P^{-1/2} in float64."""
    P_half = _assemble_P_half_matrix(ops, params)
    H_tilde = P_half @ H @ P_half
    H_tilde = 0.5 * (H_tilde + H_tilde.T)
    evals, evecs = torch.linalg.eigh(H_tilde)
    lam_max = float(evals[-1].item())
    v_max = evecs[:, -1]
    if v_warm is not None and float(torch.dot(v_max, v_warm).item()) < 0.0:
        v_max = -v_max
    return lam_max, v_max


def solve_central_flow(
    mode: str,
    init_params: List[torch.Tensor],
    loss_from_params: Callable[[List[torch.Tensor]], torch.Tensor],
    lr: float,
    total_steps: int,
    beta2: float = 0.99,
    dt: float = 0.25,
    eps: float = 1e-12,
    restoring_gamma: float = 0.5,
    fd_delta: float = 1e-6,
    bias_corrected_rate: bool = True,
    exact_hessian_fn: Optional[Callable[[List[torch.Tensor]], torch.Tensor]] = None,
    record_steps: Optional[Sequence[int]] = None,
    max_sigma2: float = 1e4,
) -> CentralFlowResult:
    """Integrate coupled Central Flow ODE via RK4 over [0, total_steps].

    Args:
        mode: 'gd', 'rmsprop', or 'shampoo_1s_left'.
        init_params: initial parameter tensors (float64).
        loss_from_params: functional loss(param_list) -> scalar tensor.
        lr: learning rate eta.
        total_steps: integer time horizon T matching discrete optimizer steps.
        beta2: second-moment EMA decay.
        dt: RK4 time step (must divide 1.0 evenly or <= 0.25).
        eps: preconditioner damping epsilon.
        restoring_gamma: Baumgarte stabilization gain preventing manifold drift.
        fd_delta: directional finite-difference step for d(lambda_max)/dt.
        bias_corrected_rate: if True, use alpha(t) = (1 - beta2) / (1 - beta2^(t+1)).
        exact_hessian_fn: optional fast analytical Hessian(params) -> (d, d) tensor.
        record_steps: integer steps at which to snapshot flattened parameters.
    """
    res = CentralFlowResult()
    W = [p.detach().clone().to(torch.float64) for p in init_params]
    record_set = set(record_steps) if record_steps is not None else set(range(0, total_steps + 1, max(1, total_steps // 100)))
    record_set.add(0)
    record_set.add(total_steps)

    # Initialize preconditioner state at t=0 matching bias-corrected discrete step 0
    loss0, g0, H0 = _eval_loss_grad_hessian(loss_from_params, W, exact_hessian_fn)
    P_state: List[Optional[torch.Tensor]] = []
    for p, g in zip(W, g0):
        if mode == "gd":
            P_state.append(None)
        elif mode == "rmsprop":
            P_state.append(g * g)
        elif mode == "shampoo_1s_left":
            if p.ndim >= 2:
                G2, _ = _to_2d(g)
                P_state.append(G2 @ G2.T)
            else:
                P_state.append(g * g)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    threshold = 2.0 / lr
    substeps_per_unit = max(1, int(round(1.0 / dt)))
    h = 1.0 / substeps_per_unit
    v_warm: Optional[torch.Tensor] = None

    def alpha_rate(t_val: float) -> float:
        if mode == "gd":
            return 0.0
        if beta2 <= 0.0:
            return 1.0
        if bias_corrected_rate:
            denom = max(1.0 - (beta2 ** (t_val + 1.0)), 1e-12)
            return (1.0 - beta2) / denom
        return 1.0 - beta2

    def eval_lambda_max_only(
        W_cur: List[torch.Tensor], P_cur: List[Optional[torch.Tensor]]
    ) -> float:
        ops_c = _build_precond_blocks(mode, W_cur, P_cur, eps)
        if exact_hessian_fn is not None:
            H_c = exact_hessian_fn(W_cur).detach().to(torch.float64)
        else:
            p_h = [torch.nn.Parameter(p.detach().clone().to(torch.float64)) for p in W_cur]
            H_c = compute_exact_hessian(lambda: loss_from_params(p_h), p_h)
        P_half = _assemble_P_half_matrix(ops_c, W_cur)
        H_tilde = P_half @ H_c @ P_half
        H_tilde = 0.5 * (H_tilde + H_tilde.T)
        return float(torch.linalg.eigvalsh(H_tilde)[-1].item())

    def compute_rhs(
        t_val: float,
        W_cur: List[torch.Tensor],
        P_cur: List[Optional[torch.Tensor]],
        log_diag: bool = False,
    ) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]], Dict[str, float]]:
        nonlocal v_warm
        loss_val, grads, H = _eval_loss_grad_hessian(loss_from_params, W_cur, exact_hessian_fn)
        ops = _build_precond_blocks(mode, W_cur, P_cur, eps)
        lam_pre, v_max = _top_eig_precond(H, ops, W_cur, v_warm=v_warm)
        v_warm = v_max.detach()

        lam_raw = float(torch.linalg.eigvalsh(H)[-1].item()) if log_diag else 0.0
        a_rate = alpha_rate(t_val)

        # Smooth drift F0
        p_inv_g = _apply_ops(ops, grads, half=False)
        F0_W = [-lr * ug for ug in p_inv_g]
        F0_P: List[Optional[torch.Tensor]] = []
        for p, g, st in zip(W_cur, grads, P_cur):
            if mode == "gd":
                F0_P.append(None)
            elif mode == "rmsprop":
                assert st is not None
                F0_P.append(a_rate * (g * g - st))
            elif mode == "shampoo_1s_left":
                assert st is not None
                if p.ndim >= 2:
                    G2, _ = _to_2d(g)
                    F0_P.append(a_rate * (G2 @ G2.T - st))
                else:
                    F0_P.append(a_rate * (g * g - st))

        sigma2_val = 0.0
        # Edge regime check
        if lam_pre >= threshold - 1e-9:
            v_list = unflatten_like(v_max, W_cur)
            u_max_list = _apply_ops(ops, v_list, half=True)
            u_max_flat = flatten_tensors(u_max_list, dtype=torch.float64)
            dg_flat = H @ u_max_flat
            dg_list = unflatten_like(dg_flat, W_cur)

            # Third-order drift vector grad_W <U_max, H[U_max]>
            drift_vec = _grad_of_quad_form(loss_from_params, W_cur, u_max_list)
            p_inv_drift = _apply_ops(ops, drift_vec, half=False)
            F1_W = [-0.5 * lr * d for d in p_inv_drift]
            F1_P: List[Optional[torch.Tensor]] = []
            for p, dg, st in zip(W_cur, dg_list, P_cur):
                if mode == "gd":
                    F1_P.append(None)
                elif mode == "rmsprop":
                    F1_P.append(a_rate * (dg * dg))
                elif mode == "shampoo_1s_left":
                    if p.ndim >= 2:
                        dG2, _ = _to_2d(dg)
                        F1_P.append(a_rate * (dG2 @ dG2.T))
                    else:
                        F1_P.append(a_rate * (dg * dg))

            # Directional finite differences for d(lambda_max)/dt = a + b * sigma^2
            def _dir_deriv(dW, dP) -> float:
                norm_d = math.sqrt(
                    sum(float(torch.sum(x * x).item()) for x in dW)
                    + sum(float(torch.sum(x * x).item()) for x in dP if x is not None)
                )
                if norm_d < 1e-18:
                    return 0.0
                step = fd_delta / max(norm_d, 1.0)
                W_p = [w + step * dw for w, dw in zip(W_cur, dW)]
                W_m = [w - step * dw for w, dw in zip(W_cur, dW)]
                P_p = [
                    (s + step * ds if (s is not None and ds is not None) else None)
                    for s, ds in zip(P_cur, dP)
                ]
                P_m = [
                    (s - step * ds if (s is not None and ds is not None) else None)
                    for s, ds in zip(P_cur, dP)
                ]
                lp = eval_lambda_max_only(W_p, P_p)
                lm = eval_lambda_max_only(W_m, P_m)
                return (lp - lm) / (2.0 * step)

            a_val = _dir_deriv(F0_W, F0_P)
            b_val = _dir_deriv(F1_W, F1_P)
            target_rate = -restoring_gamma * (lam_pre - threshold)
            if b_val < -1e-12:
                raw_s2 = (target_rate - a_val) / b_val
                if raw_s2 > max_sigma2:
                    res.stiff_events.append(
                        {
                            "t": float(t_val),
                            "reason": "sigma2_clamped",
                            "raw_sigma2": float(raw_s2),
                            "a": float(a_val),
                            "b": float(b_val),
                            "lam_pre": float(lam_pre),
                        }
                    )
                    sigma2_val = max_sigma2
                else:
                    sigma2_val = max(0.0, raw_s2)
            else:
                if a_val > 1e-8 and lam_pre > threshold * 1.02:
                    res.stiff_events.append(
                        {
                            "t": float(t_val),
                            "reason": "non_negative_b_at_edge",
                            "a": float(a_val),
                            "b": float(b_val),
                            "lam_pre": float(lam_pre),
                        }
                    )
                sigma2_val = 0.0

            dW = [f0 + sigma2_val * f1 for f0, f1 in zip(F0_W, F1_W)]
            dP = [
                (f0 + sigma2_val * f1 if (f0 is not None and f1 is not None) else None)
                for f0, f1 in zip(F0_P, F1_P)
            ]
        else:
            dW = F0_W
            dP = F0_P

        diag = {
            "loss": loss_val,
            "lam_pre": lam_pre,
            "lam_raw": lam_raw,
            "sigma2": sigma2_val,
        }
        return dW, dP, diag

    def _add_state(W_a, P_a, dW, dP, scale: float):
        W_out = [w + scale * dw for w, dw in zip(W_a, dW)]
        P_out = [
            (s + scale * ds if (s is not None and ds is not None) else None)
            for s, ds in zip(P_a, dP)
        ]
        # Keep symmetric PSD structure for matrix preconditioners
        if mode == "shampoo_1s_left":
            P_clean = []
            for p, s in zip(W_out, P_out):
                if s is None:
                    P_clean.append(None)
                elif p.ndim >= 2:
                    P_clean.append(0.5 * (s + s.T))
                else:
                    P_clean.append(torch.clamp(s, min=0.0))
            P_out = P_clean
        elif mode == "rmsprop":
            P_out = [torch.clamp(s, min=0.0) if s is not None else None for s in P_out]
        return W_out, P_out

    try:
        for step in range(total_steps + 1):
            # Log at integer step
            _, _, diag0 = compute_rhs(float(step), W, P_state, log_diag=True)
            if not math.isfinite(diag0["loss"]) or not math.isfinite(diag0["lam_pre"]):
                res.status = "diverged"
                res.error_message = f"Non-finite state at step {step}"
                break
            res.times.append(float(step))
            res.losses.append(diag0["loss"])
            res.lambda_max_precond.append(diag0["lam_pre"])
            res.lambda_max_raw.append(diag0["lam_raw"])
            res.sigma2.append(diag0["sigma2"])
            if step in record_set:
                res.params_history[step] = flatten_tensors(W, dtype=torch.float64).cpu().clone()

            if step == total_steps:
                break

            # Advance from step to step + 1 via RK4 substeps
            for sub in range(substeps_per_unit):
                t_cur = float(step) + sub * h
                k1_W, k1_P, _ = compute_rhs(t_cur, W, P_state, log_diag=False)
                W2, P2 = _add_state(W, P_state, k1_W, k1_P, 0.5 * h)
                k2_W, k2_P, _ = compute_rhs(t_cur + 0.5 * h, W2, P2, log_diag=False)
                W3, P3 = _add_state(W, P_state, k2_W, k2_P, 0.5 * h)
                k3_W, k3_P, _ = compute_rhs(t_cur + 0.5 * h, W3, P3, log_diag=False)
                W4, P4 = _add_state(W, P_state, k3_W, k3_P, h)
                k4_W, k4_P, _ = compute_rhs(t_cur + h, W4, P4, log_diag=False)

                W = [
                    w + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                    for w, a, b, c, d in zip(W, k1_W, k2_W, k3_W, k4_W)
                ]
                P_new: List[Optional[torch.Tensor]] = []
                for p, s, a, b, c, d in zip(W, P_state, k1_P, k2_P, k3_P, k4_P):
                    if s is None:
                        P_new.append(None)
                    else:
                        sn = s + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                        if mode == "shampoo_1s_left" and p.ndim >= 2:
                            sn = 0.5 * (sn + sn.T)
                        elif mode in ("rmsprop", "shampoo_1s_left"):
                            sn = torch.clamp(sn, min=0.0)
                        P_new.append(sn)
                P_state = P_new

                w_norm = float(torch.linalg.norm(flatten_tensors(W, dtype=torch.float64)).item())
                if not math.isfinite(w_norm) or w_norm > 1e6:
                    res.status = "diverged"
                    res.error_message = f"Blowup at t={t_cur:.3f}, ||W||={w_norm:.3e}"
                    return res
    except Exception as exc:
        res.status = "error"
        res.error_message = f"{type(exc).__name__}: {exc}"

    return res
