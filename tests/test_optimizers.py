"""Unit tests for src/optimizers.py verifying mathematical equivalence limits."""

import torch
import torch.nn as nn
import pytest

from src.optimizers import OptimizerConfig, PreconditionedOptimizer


def _single_step_update(opt_name: str, grad: torch.Tensor, beta2: float = 0.0, eps: float = 1e-12):
    p = nn.Parameter(torch.randn_like(grad, dtype=torch.float64))
    opt = PreconditionedOptimizer(
        [p],
        OptimizerConfig(name=opt_name, lr=0.1, beta1=0.0, beta2=beta2, eps=eps),
    )
    u = opt.prepare_update([grad.clone()])[0]
    return u, opt


def test_shampoo_beta2_zero_matches_muon_square():
    torch.manual_seed(0)
    # Random full-rank square matrix with well-conditioned singular values
    A = torch.randn(8, 8, dtype=torch.float64)
    G = A + 0.5 * torch.eye(8, dtype=torch.float64)

    u_muon, _ = _single_step_update("muon_unscaled", G, beta2=0.0, eps=1e-12)
    u_1s_l, _ = _single_step_update("shampoo_1s_left", G, beta2=0.0, eps=1e-12)
    u_1s_r, _ = _single_step_update("shampoo_1s_right", G, beta2=0.0, eps=1e-12)
    u_2s, _ = _single_step_update("shampoo_2s", G, beta2=0.0, eps=1e-12)

    denom = torch.linalg.norm(u_muon, ord="fro")
    assert torch.linalg.norm(u_1s_l - u_muon, ord="fro") / denom < 1e-6
    assert torch.linalg.norm(u_1s_r - u_muon, ord="fro") / denom < 1e-6
    assert torch.linalg.norm(u_2s - u_muon, ord="fro") / denom < 1e-6


def test_shampoo_beta2_zero_matches_muon_rectangular():
    torch.manual_seed(1)
    # Tall matrix (m > n): Shampoo-1S (Right) and Shampoo-2S match Muon-Unscaled
    G_tall = torch.randn(12, 6, dtype=torch.float64)
    u_muon_t, _ = _single_step_update("muon_unscaled", G_tall, beta2=0.0, eps=1e-12)
    u_1s_r, _ = _single_step_update("shampoo_1s_right", G_tall, beta2=0.0, eps=1e-12)
    u_1s_auto, _ = _single_step_update("shampoo_1s", G_tall, beta2=0.0, eps=1e-12)
    u_2s_t, _ = _single_step_update("shampoo_2s", G_tall, beta2=0.0, eps=1e-12)

    denom_t = torch.linalg.norm(u_muon_t, ord="fro")
    assert torch.linalg.norm(u_1s_r - u_muon_t, ord="fro") / denom_t < 1e-6
    assert torch.linalg.norm(u_1s_auto - u_muon_t, ord="fro") / denom_t < 1e-6
    assert torch.linalg.norm(u_2s_t - u_muon_t, ord="fro") / denom_t < 1e-6

    # Wide matrix (m < n): Shampoo-1S (Left) and Shampoo-2S match Muon-Unscaled
    G_wide = torch.randn(6, 12, dtype=torch.float64)
    u_muon_w, _ = _single_step_update("muon_unscaled", G_wide, beta2=0.0, eps=1e-12)
    u_1s_l, _ = _single_step_update("shampoo_1s_left", G_wide, beta2=0.0, eps=1e-12)
    u_2s_w, _ = _single_step_update("shampoo_2s", G_wide, beta2=0.0, eps=1e-12)

    denom_w = torch.linalg.norm(u_muon_w, ord="fro")
    assert torch.linalg.norm(u_1s_l - u_muon_w, ord="fro") / denom_w < 1e-6
    assert torch.linalg.norm(u_2s_w - u_muon_w, ord="fro") / denom_w < 1e-6


def test_rmsprop_beta2_zero_matches_signgd():
    torch.manual_seed(2)
    g = torch.randn(32, dtype=torch.float64)
    g = torch.where(g.abs() < 0.05, torch.sign(g) * 0.2 + 0.1, g)

    u_sign, _ = _single_step_update("signgd_unscaled", g, beta2=0.0, eps=1e-12)
    u_rms, _ = _single_step_update("rmsprop", g, beta2=0.0, eps=1e-12)

    rel_err = torch.linalg.norm(u_rms - u_sign) / torch.linalg.norm(u_sign)
    assert rel_err < 1e-6


def test_scaled_steepest_descent_identities():
    torch.manual_seed(3)
    G = torch.randn(6, 6, dtype=torch.float64)
    u_muon_s, _ = _single_step_update("muon_scaled", G, beta2=0.0, eps=1e-12)
    nuc = torch.linalg.svdvals(G).sum()
    assert torch.isclose(torch.sum(G * u_muon_s), nuc * nuc, rtol=1e-10)

    g = torch.randn(20, dtype=torch.float64)
    u_sign_s, _ = _single_step_update("signgd_scaled", g, beta2=0.0, eps=1e-12)
    l1 = g.abs().sum()
    assert torch.isclose(torch.dot(g, u_sign_s), l1 * l1, rtol=1e-10)


def test_hyperball_preserves_frobenius_norm():
    torch.manual_seed(4)
    W0 = torch.randn(8, 8, dtype=torch.float64)
    r0 = float(torch.linalg.norm(W0, ord="fro").item())
    p = nn.Parameter(W0.clone())
    opt = PreconditionedOptimizer([p], OptimizerConfig(name="hyperball_muon", lr=0.05))
    for _ in range(10):
        g = torch.randn_like(p)
        opt.step([g])
        assert abs(float(torch.linalg.norm(p.data, ord="fro").item()) - r0) < 1e-12
