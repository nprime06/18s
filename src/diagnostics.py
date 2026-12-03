"""Oscillation FFT, mode projections, preconditioner staleness, and Kronecker alignment diagnostics."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import torch

from .hessian import flatten_tensors


def compute_norms(
    grads: Sequence[torch.Tensor], updates: Sequence[torch.Tensor]
) -> Dict[str, float]:
    g_flat = flatten_tensors(grads, dtype=torch.float64)
    u_flat = flatten_tensors(updates, dtype=torch.float64)
    g_l2 = float(torch.linalg.norm(g_flat).item())
    g_l1 = float(g_flat.abs().sum().item())
    u_l2 = float(torch.linalg.norm(u_flat).item())
    g_nuc = 0.0
    for g in grads:
        g64 = g.detach().to(torch.float64)
        if g64.ndim >= 2:
            mat = g64.reshape(g64.shape[0], -1)
            g_nuc += float(torch.linalg.svdvals(mat).sum().item())
        else:
            g_nuc += float(g64.abs().sum().item())
    return {
        "grad_l2": g_l2,
        "grad_l1": g_l1,
        "grad_nuc": g_nuc,
        "update_l2": u_l2,
    }


def cosine_similarity_lists(
    a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]
) -> float:
    fa = flatten_tensors(a, dtype=torch.float64)
    fb = flatten_tensors(b, dtype=torch.float64)
    na = float(torch.linalg.norm(fa).item())
    nb = float(torch.linalg.norm(fb).item())
    if na < 1e-30 or nb < 1e-30:
        return float("nan")
    return float(torch.dot(fa, fb).item() / (na * nb))


def preconditioner_drift(
    p_inv_g_curr: Sequence[torch.Tensor],
    p_inv_g_prev: Optional[Sequence[torch.Tensor]],
) -> float:
    """Delta P_t = ||P_t^{-1}(g_t) - P_{t-1}^{-1}(g_t)||_2 / ||P_t^{-1}(g_t)||_2."""
    if p_inv_g_prev is None:
        return 0.0
    c = flatten_tensors(p_inv_g_curr, dtype=torch.float64)
    p = flatten_tensors(p_inv_g_prev, dtype=torch.float64)
    nc = float(torch.linalg.norm(c).item())
    if nc < 1e-30:
        return 0.0
    return float(torch.linalg.norm(c - p).item() / nc)


def rolling_mean_detrend(trajectory: np.ndarray, window: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Compute centered rolling mean w_bar and detrended deviation delta_w = w - w_bar.

    trajectory: shape (T, d).
    Returns: (w_bar, delta_w) each of shape (T, d).
    """
    T, d = trajectory.shape
    w_bar = np.empty_like(trajectory)
    half = window // 2
    # Cumulative sum for O(T * d) rolling average
    csum = np.vstack([np.zeros((1, d), dtype=trajectory.dtype), np.cumsum(trajectory, axis=0)])
    for t in range(T):
        lo = max(0, t - half)
        hi = min(T, t + half + 1)
        w_bar[t] = (csum[hi] - csum[lo]) / float(hi - lo)
    return w_bar, trajectory - w_bar


def oscillation_fft_summary(signal_1d: np.ndarray) -> Dict[str, float]:
    """Dominant FFT frequency (cycles/step, 0.5 = period-2) and oscillation energy."""
    sig = np.asarray(signal_1d, dtype=np.float64)
    sig = sig - np.mean(sig)
    n = len(sig)
    if n < 4:
        return {"dom_freq": 0.0, "period": float("inf"), "energy": 0.0, "period2_frac": 0.0}
    spec = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    spec[0] = 0.0
    total = float(np.sum(spec))
    if total <= 1e-30:
        return {"dom_freq": 0.0, "period": float("inf"), "energy": 0.0, "period2_frac": 0.0}
    idx = int(np.argmax(spec))
    dom_freq = float(freqs[idx])
    period = 1.0 / dom_freq if dom_freq > 1e-12 else float("inf")
    # Fraction of energy near Nyquist (f >= 0.45)
    p2_frac = float(np.sum(spec[freqs >= 0.45]) / total)
    return {
        "dom_freq": dom_freq,
        "period": period,
        "energy": float(np.mean(sig ** 2)),
        "period2_frac": p2_frac,
    }


def mode_oscillation_energies(
    delta_w: np.ndarray,
    evecs_cols: np.ndarray,
    k: int = 30,
) -> np.ndarray:
    """Compute |<delta_w_t, v_j>|^2 for j = 0..k-1.

    delta_w: shape (T, d)
    evecs_cols: shape (d, >=k), columns are unit eigenvectors (descending eigenvalue order)
    Returns: shape (T, k_eff)
    """
    k_eff = min(k, evecs_cols.shape[1])
    V = evecs_cols[:, :k_eff]
    proj = delta_w @ V
    return proj ** 2


def kronecker_subspace_alignment(
    H_block: torch.Tensor,
    m: int,
    n: int,
    L_hat: Optional[torch.Tensor] = None,
    R_hat: Optional[torch.Tensor] = None,
    top_k: int = 4,
) -> Dict[str, float]:
    """Measure overlap between Shampoo L_hat / R_hat top subspaces and empirical Hessian row/col contractions.

    For a parameter matrix W in R^{m x n}, reshape its Hessian block H_block in R^{(mn) x (mn)}
    to H[i, j, i', j']. The row-contraction is H_row[i, i'] = sum_j H[i, j, i', j] and
    the col-contraction is H_col[j, j'] = sum_i H[i, j, i, j'].
    Computes normalized subspace overlap ||U_1^T U_2||_F^2 / k in [0, 1] and cosine similarity.
    """
    H4 = H_block.detach().to(torch.float64).cpu().reshape(m, n, m, n)
    H_row = torch.einsum("ijpj->ip", H4)
    H_row = 0.5 * (H_row + H_row.T)
    H_col = torch.einsum("ijip->jp", H4)
    H_col = 0.5 * (H_col + H_col.T)

    def _compare(A: torch.Tensor, B: torch.Tensor, k: int) -> Tuple[float, float]:
        A64 = 0.5 * (A.detach().to(torch.float64).cpu() + A.detach().to(torch.float64).cpu().T)
        B64 = 0.5 * (B.detach().to(torch.float64).cpu() + B.detach().to(torch.float64).cpu().T)
        k_eff = min(k, A64.shape[0])
        _, UA = torch.linalg.eigh(A64)
        _, UB = torch.linalg.eigh(B64)
        UA_top = UA[:, -k_eff:]
        UB_top = UB[:, -k_eff:]
        overlap = float(torch.sum((UA_top.T @ UB_top) ** 2).item() / k_eff)
        # Matrix cosine similarity (Frobenius)
        na = float(torch.linalg.norm(A64, ord="fro").item())
        nb = float(torch.linalg.norm(B64, ord="fro").item())
        cos = float(torch.sum(A64 * B64).item() / (na * nb)) if (na > 1e-30 and nb > 1e-30) else float("nan")
        return overlap, cos

    out: Dict[str, float] = {}
    if L_hat is not None:
        ov, cos = _compare(L_hat, H_row, top_k)
        out["L_subspace_overlap"] = ov
        out["L_matrix_cosine"] = cos
    if R_hat is not None:
        ov, cos = _compare(R_hat, H_col, top_k)
        out["R_subspace_overlap"] = ov
        out["R_matrix_cosine"] = cos
    return out
