"""Sanity tests for src/central_flow.py on 2D quadratic/river-valley and 4x4 deep linear model."""

import numpy as np
import torch
import pytest

from src.central_flow import solve_central_flow
from src.diagnostics import rolling_mean_detrend
from src.models import DeepLinearMF, RiverValley2D
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.runner import run_deterministic_experiment


def test_central_flow_gd_on_2d_river_valley():
    lr = 0.08
    steps = 120
    model = RiverValley2D(x0=-1.0, y0=0.25)
    init_params = [p.detach().clone() for p in model.parameters()]

    def loss_from_params(ps):
        x, y = ps[0][0], ps[0][1]
        return 0.5 * torch.exp(2.0 * x) * (y ** 2) + 0.5 * 0.1 * ((x - 2.0) ** 2)

    ode = solve_central_flow(
        mode="gd",
        init_params=init_params,
        loss_from_params=loss_from_params,
        lr=lr,
        total_steps=steps,
        dt=0.25,
    )
    assert ode.status == "ok"
    assert len(ode.losses) == steps + 1
    assert ode.losses[-1] < ode.losses[0]
    # Check sharpness stays bounded near 2/lr = 25.0
    assert max(ode.lambda_max_precond) <= (2.0 / lr) * 1.15


def test_central_flow_shampoo_1s_on_4x4_deep_linear():
    """Verify One-Sided Shampoo Central Flow matches discrete rolling mean on 4x4 DeepLinearMF."""
    dim = 4
    lr = 0.015
    beta2 = 0.99
    steps = 80

    model_disc = DeepLinearMF(dim=dim, rank=2, sigma_init=0.1, seed=0, target_seed=42)
    init_params = [p.detach().clone() for p in model_disc.parameters()]
    M_star = model_disc.M_star.clone()

    def loss_from_params(ps):
        diff = ps[0] @ ps[1] - M_star
        return 0.5 * torch.sum(diff * diff)

    def exact_hessian_fn(ps):
        W2, W1 = ps[0], ps[1]
        R = W2 @ W1 - M_star
        eye = torch.eye(dim, dtype=torch.float64)
        H22 = torch.kron(eye, W1 @ W1.T)
        H11 = torch.kron(W2.T @ W2, eye)
        H21 = torch.kron(W2, W1) + torch.einsum("ik,jp->ijpk", R, eye).reshape(dim * dim, dim * dim)
        H = torch.cat([torch.cat([H22, H21], dim=1), torch.cat([H21.T, H11], dim=1)], dim=0)
        return 0.5 * (H + H.T)

    # Run discrete Shampoo-1S (Left)
    disc = run_deterministic_experiment(
        model=model_disc,
        loss_fn=model_disc,
        opt_config=OptimizerConfig(name="shampoo_1s_left", lr=lr, beta1=0.0, beta2=beta2, eps=1e-12),
        num_steps=steps + 1,
        hessian_mode="exact",
        diag_every=1,
        spectrum_every=1,
        worst_case_every=0,
        record_trajectory=True,
    )
    assert disc["status"] == "ok"

    # Run Central Flow ODE
    ode = solve_central_flow(
        mode="shampoo_1s_left",
        init_params=init_params,
        loss_from_params=loss_from_params,
        lr=lr,
        total_steps=steps,
        beta2=beta2,
        dt=0.25,
        eps=1e-12,
        exact_hessian_fn=exact_hessian_fn,
        record_steps=list(range(0, steps + 1, 10)),
    )
    assert ode.status == "ok"
    assert len(ode.losses) == steps + 1

    # Compare rolling mean of discrete trajectory against ODE trajectory
    w_bar, _ = rolling_mean_detrend(disc["trajectory"], window=10)
    rel_errs = []
    for t in range(10, steps + 1, 10):
        w_ode = ode.params_history[t].numpy()
        rel = np.linalg.norm(w_bar[t] - w_ode) / (np.linalg.norm(w_ode) + 1e-12)
        rel_errs.append(rel)
    assert max(rel_errs) < 0.15, f"Central Flow discrepancy too large: {rel_errs}"
