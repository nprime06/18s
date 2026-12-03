"""Automated LR bracketing and deterministic full-batch experiment runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

from .diagnostics import (
    compute_norms,
    cosine_similarity_lists,
    preconditioner_drift,
)
from .hessian import (
    HVPOperator,
    compute_exact_hessian,
    flatten_tensors,
    lanczos_top_k,
    unflatten_like,
)
from .optimizers import OptimizerConfig, PreconditionedOptimizer
from .sharpness import (
    compute_alignment_ratio,
    compute_effective_sharpness,
    exact_preconditioned_spectrum,
    lanczos_preconditioned_spectrum,
    solve_linf_sharpness_exact_matrix,
    solve_linf_sharpness_hvp,
    solve_spectral_sharpness_hvp,
    solve_spectral_sharpness_matrix,
    spectrum_metrics,
)


def _default_lr_grid(opt_name: str) -> List[float]:
    if opt_name in ("signgd_unscaled", "muon_unscaled", "rmsprop", "shampoo_1s", "shampoo_1s_left", "shampoo_1s_right", "shampoo_2s", "soap", "hyperball_gd", "hyperball_muon"):
        return [float(x) for x in np.logspace(-4.0, 0.0, 17)]
    if opt_name in ("signgd_scaled", "muon_scaled"):
        return [float(x) for x in np.logspace(-4.5, 0.5, 17)]
    # gd
    return [float(x) for x in np.logspace(-3.0, 1.5, 17)]


def bracket_learning_rates(
    model_factory: Callable[[], nn.Module],
    loss_fn_factory: Callable[[nn.Module], Callable[[], torch.Tensor]],
    opt_name: str,
    beta1: float = 0.0,
    beta2: float = 0.99,
    soap_refresh: int = 1,
    pilot_steps: int = 150,
    lr_grid: Optional[Sequence[float]] = None,
    diag_every: int = 10,
    diverge_factor: float = 50.0,
) -> Dict[str, Any]:
    """Run a fast pilot across a log-spaced LR grid to locate [eta_eos_low, eta_max_stable).

    Returns dict with:
      - pilot_records: list of per-LR summaries
      - eta_eos_low, eta_max_stable
      - bracketed: {'sub_eos': ..., 'mid_eos': ..., 'near_divergent': ...}
    """
    grid = list(lr_grid) if lr_grid is not None else _default_lr_grid(opt_name)
    records: List[Dict[str, Any]] = []

    for lr in grid:
        model = model_factory()
        loss_fn = loss_fn_factory(model)
        params = [p for p in model.parameters() if p.requires_grad]
        cfg = OptimizerConfig(
            name=opt_name, lr=lr, beta1=beta1, beta2=beta2, soap_refresh=soap_refresh
        )
        opt = PreconditionedOptimizer(params, cfg)

        loss0 = float(loss_fn().detach().item())
        diverged = False
        diverge_step = -1
        final_loss = loss0
        min_loss = loss0
        eta_seff_vals: List[float] = []
        cos_vals: List[float] = []
        prev_u: Optional[List[torch.Tensor]] = None

        for step in range(pilot_steps):
            loss = loss_fn()
            lval = float(loss.detach().item())
            if not math.isfinite(lval) or lval > max(diverge_factor * max(loss0, 1.0), 1e4):
                diverged = True
                diverge_step = step
                final_loss = lval
                break
            final_loss = lval
            min_loss = min(min_loss, lval)

            grads = list(torch.autograd.grad(loss, params, create_graph=False))
            updates = opt.prepare_update(grads)

            if prev_u is not None:
                c = cosine_similarity_lists(updates, prev_u)
                if math.isfinite(c):
                    cos_vals.append(c)
            prev_u = [u.detach().clone() for u in updates]

            if step % diag_every == 0 or step == pilot_steps - 1:
                hvp_op = HVPOperator(loss_fn, params)
                try:
                    hu = hvp_op.hvp_list(updates)
                finally:
                    hvp_op.close()
                seff = compute_effective_sharpness(grads, updates, hu)["s_eff"]
                if math.isfinite(seff):
                    eta_seff_vals.append(lr * seff)

            opt.apply_update(updates)

        tail_seff = eta_seff_vals[len(eta_seff_vals) // 2 :] if eta_seff_vals else []
        median_eta_seff = float(np.median(tail_seff)) if tail_seff else float("nan")
        max_eta_seff = float(np.max(eta_seff_vals)) if eta_seff_vals else float("nan")
        mean_cos = float(np.mean(cos_vals[len(cos_vals) // 2 :])) if cos_vals else float("nan")

        # Mark as non-diverging if finite and didn't blow up well past initial loss
        stable = (not diverged) and math.isfinite(final_loss) and (final_loss <= max(5.0 * loss0, loss0 + 1.0))
        records.append(
            {
                "lr": lr,
                "loss0": loss0,
                "final_loss": final_loss,
                "min_loss": min_loss,
                "stable": stable,
                "diverged": diverged,
                "diverge_step": diverge_step,
                "median_eta_seff": median_eta_seff,
                "max_eta_seff": max_eta_seff,
                "mean_cos": mean_cos,
            }
        )

    stable_recs = [r for r in records if r["stable"]]
    if not stable_recs:
        # Fallback to smallest grid LR
        base = grid[0]
        bracketed = {"sub_eos": base * 0.25, "mid_eos": base * 0.5, "near_divergent": base}
        return {
            "opt_name": opt_name,
            "beta1": beta1,
            "beta2": beta2,
            "pilot_records": records,
            "eta_eos_low": base * 0.5,
            "eta_max_stable": base,
            "bracketed": bracketed,
            "warning": "No stable LR found on pilot grid; using scaled-down fallback",
        }

    # Find EoS LRs where median or max eta * S_eff reaches ~1.5..2.5 while stable
    eos_recs = [
        r
        for r in stable_recs
        if (math.isfinite(r["median_eta_seff"]) and r["median_eta_seff"] >= 1.4)
        or (math.isfinite(r["max_eta_seff"]) and r["max_eta_seff"] >= 1.75)
    ]
    eta_max_stable = max(r["lr"] for r in stable_recs)

    if eos_recs:
        eta_eos_low = min(r["lr"] for r in eos_recs)
        # sub_eos: strictly below eta_eos_low (best stable below EoS or 0.35 * eta_eos_low)
        below = [r["lr"] for r in stable_recs if r["lr"] < eta_eos_low]
        sub_eos = below[-1] if below else eta_eos_low * 0.3
        # mid_eos: geometric midpoint of [eta_eos_low, eta_max_stable], biased toward EoS
        mid_eos = math.sqrt(eta_eos_low * eta_max_stable)
        # near_divergent: largest stable LR (or slightly below max_stable if close)
        near_div = eta_max_stable
        if abs(mid_eos - near_div) / max(near_div, 1e-12) < 0.15:
            mid_eos = eta_eos_low
            sub_eos = eta_eos_low * 0.35
    else:
        # Pick best converging stable LR as mid_eos
        best_rec = min(stable_recs, key=lambda r: r["final_loss"])
        eta_eos_low = best_rec["lr"]
        sub_eos = eta_eos_low * 0.3
        mid_eos = eta_eos_low
        near_div = eta_max_stable if eta_max_stable > mid_eos * 1.2 else eta_max_stable * 1.25

    return {
        "opt_name": opt_name,
        "beta1": beta1,
        "beta2": beta2,
        "pilot_records": records,
        "eta_eos_low": float(eta_eos_low),
        "eta_max_stable": float(eta_max_stable),
        "bracketed": {
            "sub_eos": float(sub_eos),
            "mid_eos": float(mid_eos),
            "near_divergent": float(near_div),
        },
    }


def run_deterministic_experiment(
    model: nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    opt_config: OptimizerConfig,
    num_steps: int,
    eval_fn: Optional[Callable[[], Dict[str, float]]] = None,
    hessian_mode: str = "exact",  # 'exact', 'lanczos', or 'none'
    diag_every: int = 1,
    spectrum_every: int = 1,
    worst_case_every: int = 10,
    lanczos_k: int = 20,
    lanczos_iters: int = 45,
    record_trajectory: bool = False,
    diverge_threshold: float = 1e6,
    custom_step_hook: Optional[Callable[[int, nn.Module, PreconditionedOptimizer], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run a deterministic full-batch optimization experiment with full EoS diagnostics."""
    t_start = time.time()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = PreconditionedOptimizer(params, opt_config)
    dim = sum(p.numel() for p in params)
    has_2d = any(p.ndim >= 2 for p in params)

    history: List[Dict[str, Any]] = []
    traj_w: List[np.ndarray] = []
    prev_u: Optional[List[torch.Tensor]] = None
    status = "ok"
    anomaly: Optional[Dict[str, Any]] = None

    loss0 = float(loss_fn().detach().item())

    for step in range(num_steps):
        loss = loss_fn()
        lval = float(loss.detach().item())
        if not math.isfinite(lval) or lval > max(diverge_threshold, 1e4 * max(loss0, 1.0)):
            status = "diverged"
            anomaly = {
                "step": step,
                "loss": lval,
                "optimizer": opt_config.name,
                "lr": opt_config.lr,
                "beta1": opt_config.beta1,
                "beta2": opt_config.beta2,
                "reason": "loss_diverged_or_nan",
            }
            break

        grads = list(torch.autograd.grad(loss, params, create_graph=False))

        # Preconditioner drift: evaluate P_{t-1}^{-1}(g_t) before updating state
        prev_pg: Optional[List[torch.Tensor]] = None
        if opt.has_preconditioner_state():
            prev_pg = opt.apply_precond_inv(grads)

        updates = opt.prepare_update(grads)
        curr_pg = opt.apply_precond_inv(grads)
        p_drift = preconditioner_drift(curr_pg, prev_pg)

        cos_u = cosine_similarity_lists(updates, prev_u) if prev_u is not None else float("nan")
        prev_u = [u.detach().clone() for u in updates]

        if record_trajectory:
            traj_w.append(flatten_tensors(params, dtype=torch.float64).detach().cpu().numpy())

        do_diag = (step % diag_every == 0) or (step == num_steps - 1)
        do_spec = (hessian_mode != "none") and ((step % spectrum_every == 0) or (step == num_steps - 1))
        do_worst = (hessian_mode != "none") and (worst_case_every > 0) and ((step % worst_case_every == 0) or (step == num_steps - 1))

        rec: Dict[str, Any] = {
            "step": step,
            "loss": lval,
            "cos_u": cos_u,
            "precond_drift": p_drift,
        }

        if do_diag:
            rec.update(compute_norms(grads, updates))
            if eval_fn is not None:
                with torch.no_grad():
                    rec.update(eval_fn())
            if custom_step_hook is not None:
                rec.update(custom_step_hook(step, model, opt))

        if do_diag or do_spec or do_worst:
            if hessian_mode == "exact":
                if hasattr(model, "exact_hessian"):
                    H = model.exact_hessian().to(torch.float64)
                else:
                    H = compute_exact_hessian(loss_fn, params)

                def _hvp_list_exact(vs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
                    vf = flatten_tensors(vs, dtype=torch.float64).to(H.device)
                    return unflatten_like(H @ vf, params)

                hu = _hvp_list_exact(updates)
                rec.update(compute_effective_sharpness(grads, updates, hu))

                if do_spec:
                    raw_ev = torch.flip(torch.linalg.eigvalsh(H.cpu()), dims=[0])
                    pre_ev, _ = exact_preconditioned_spectrum(H, opt.apply_precond_inv_sqrt, params)
                    rm = spectrum_metrics(raw_ev)
                    pm = spectrum_metrics(pre_ev)
                    rec["raw_lambda_max"] = rm["lambda_max"]
                    rec["raw_kappa_5"] = rm["kappa_5"]
                    rec["raw_kappa_10"] = rm["kappa_10"]
                    rec["raw_eff_rank"] = rm["effective_rank"]
                    rec["raw_top_evals"] = rm["top_evals"]
                    rec["pre_lambda_max"] = pm["lambda_max"]
                    rec["pre_kappa_5"] = pm["kappa_5"]
                    rec["pre_kappa_10"] = pm["kappa_10"]
                    rec["pre_eff_rank"] = pm["effective_rank"]
                    rec["pre_top_evals"] = pm["top_evals"]

                if do_worst:
                    s_inf, _ = solve_linf_sharpness_exact_matrix(H, restarts=12, seed=step)
                    rho_inf, _ = compute_alignment_ratio(grads, _hvp_list_exact, params, "linf", s_inf)
                    rec["s_linf"] = s_inf
                    rec["rho_linf"] = rho_inf
                    if has_2d:
                        s_op = solve_spectral_sharpness_matrix(H, params, restarts=12, seed=step, init_list=grads)
                        rho_op, _ = compute_alignment_ratio(grads, _hvp_list_exact, params, "spectral", s_op)
                        rec["s_op"] = s_op
                        rec["rho_op"] = rho_op

            elif hessian_mode == "lanczos":
                hvp_op = HVPOperator(loss_fn, params)
                try:
                    hu = hvp_op.hvp_list(updates)
                    rec.update(compute_effective_sharpness(grads, updates, hu))

                    if do_spec:
                        raw_ev, _ = lanczos_top_k(
                            hvp_op.hvp_flat,
                            dim=dim,
                            k=lanczos_k,
                            num_iters=lanczos_iters,
                            device=params[0].device,
                            seed=step,
                        )
                        pre_ev = lanczos_preconditioned_spectrum(
                            hvp_op.hvp_flat,
                            opt.apply_precond_inv_sqrt,
                            params,
                            k=lanczos_k,
                            num_iters=lanczos_iters,
                            seed=step,
                        )
                        rm = spectrum_metrics(raw_ev)
                        pm = spectrum_metrics(pre_ev)
                        rec["raw_lambda_max"] = rm["lambda_max"]
                        rec["raw_kappa_5"] = rm["kappa_5"]
                        rec["raw_kappa_10"] = rm["kappa_10"]
                        rec["raw_eff_rank"] = rm["effective_rank"]
                        rec["raw_top_evals"] = rm["top_evals"]
                        rec["pre_lambda_max"] = pm["lambda_max"]
                        rec["pre_kappa_5"] = pm["kappa_5"]
                        rec["pre_kappa_10"] = pm["kappa_10"]
                        rec["pre_eff_rank"] = pm["effective_rank"]
                        rec["pre_top_evals"] = pm["top_evals"]

                    if do_worst:
                        g_flat = flatten_tensors(grads, dtype=torch.float64)
                        s_inf = solve_linf_sharpness_hvp(
                            hvp_op.hvp_flat,
                            dim=dim,
                            device=params[0].device,
                            restarts=10,
                            max_iters=10,
                            seed=step,
                            init_vecs=[g_flat],
                        )
                        rho_inf, _ = compute_alignment_ratio(grads, hvp_op.hvp_list, params, "linf", s_inf)
                        rec["s_linf"] = s_inf
                        rec["rho_linf"] = rho_inf
                        if has_2d:
                            s_op = solve_spectral_sharpness_hvp(
                                hvp_op.hvp_list,
                                params,
                                restarts=10,
                                max_iters=10,
                                seed=step,
                                init_list=grads,
                            )
                            rho_op, _ = compute_alignment_ratio(grads, hvp_op.hvp_list, params, "spectral", s_op)
                            rec["s_op"] = s_op
                            rec["rho_op"] = rho_op
                finally:
                    hvp_op.close()

        if do_diag or do_spec or do_worst:
            history.append(rec)

        opt.apply_update(updates)

    wall_sec = time.time() - t_start
    result: Dict[str, Any] = {
        "config": {
            "name": opt_config.name,
            "lr": opt_config.lr,
            "beta1": opt_config.beta1,
            "beta2": opt_config.beta2,
            "soap_refresh": opt_config.soap_refresh,
            "fallback_1d_count": len(opt.fallback_1d_indices),
        },
        "status": status,
        "anomaly": anomaly,
        "wall_seconds": wall_sec,
        "num_steps_completed": len(history) if diag_every == 1 else (anomaly["step"] if anomaly else num_steps),
        "history": history,
    }
    if record_trajectory:
        result["trajectory"] = np.asarray(traj_w, dtype=np.float64)
    return result
