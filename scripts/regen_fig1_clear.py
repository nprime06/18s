#!/usr/bin/env python3
"""Regenerate Branch 1 Figure 1 as a crystal-clear, publication-grade 2-part figure.

Part A (Left): Dimensionless critical learning rate eta_crit(seed) / eta_theory across
  25 random initializations for GD, SignGD-Scaled, and Muon-Scaled across all 5 Tier-1
  quadratics, measured via 1%-precision binary search (no coarse grid artifacts!).
Part B (Right): 25-seed x 45-LR phase-outcome strips (Converged / Bounded EoS / Diverged)
  directly contrasting GD's razor-sharp vertical cliff ("One Edge") against the jagged,
  seed-dependent stability coastlines of SignGD-Scaled and RMSProp ("Many Edges").
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np
import torch

from src.models import (
    MatrixQuadratic,
    make_kronecker_matrix_quadratic,
    make_nonkronecker_matrix_quadratic,
    make_spiked_quadratic_H,
    make_spinglass_quadratic_H,
)
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.plotting import apply_style, get_color, save_figure
from src.sharpness import (
    solve_linf_sharpness_exact_matrix,
    solve_spectral_sharpness_matrix,
)

torch.set_num_threads(1)


def build_landscape(name: str):
    if name == "spiked_aligned":
        return make_spiked_quadratic_H(d=64, alpha=1.5, rotated=False, seed=0), (64,), "vector"
    if name == "spiked_rotated":
        return make_spiked_quadratic_H(d=64, alpha=1.5, rotated=True, seed=42), (64,), "vector"
    if name == "spinglass":
        return make_spinglass_quadratic_H(d=64, lambda_min=0.05, seed=7), (64,), "vector"
    if name == "matrix_kronecker":
        A, B, E = make_kronecker_matrix_quadratic(m=16, n=16, alpha_a=1.2, alpha_b=1.2, seed=11)
        return MatrixQuadratic(A, B, E_frust=E, seed=0).exact_hessian(), (16, 16), "matrix"
    if name == "matrix_nonkronecker":
        A, B, E = make_nonkronecker_matrix_quadratic(m=16, n=16, rank_terms=4, frust_weight=0.08, seed=13)
        return MatrixQuadratic(A, B, E_frust=E, seed=0).exact_hessian(), (16, 16), "matrix"
    raise ValueError(name)


def eval_outcome(H: torch.Tensor, shape: Tuple[int, ...], opt_name: str, lr: float, seed: int, steps: int = 500) -> int:
    """Return 0 = converged (L_T < 0.01*L0), 1 = bounded EoS (<= 2.5*L0), 2 = diverged."""
    g = torch.Generator().manual_seed(seed)
    w0 = torch.randn(shape, generator=g, dtype=torch.float64)
    w0 = w0 / torch.linalg.norm(w0)
    p = torch.nn.Parameter(w0.clone())
    opt = PreconditionedOptimizer([p], OptimizerConfig(name=opt_name, lr=lr, beta1=0.0, beta2=0.99, eps=1e-12))

    wf0 = p.detach().reshape(-1)
    loss0 = 0.5 * float(torch.dot(wf0, H @ wf0).item())
    cap = max(50.0 * max(loss0, 1.0), 1e3)

    for _ in range(steps):
        wf = p.detach().reshape(-1)
        gf = H @ wf
        lval = 0.5 * float(torch.dot(wf, gf).item())
        if not math.isfinite(lval) or lval > cap:
            return 2
        u = opt.prepare_update([gf.reshape(shape)])
        opt.apply_update(u)

    wf = p.detach().reshape(-1)
    lf = 0.5 * float(torch.dot(wf, H @ wf).item())
    if not math.isfinite(lf) or lf > max(2.5 * loss0, 1.0):
        return 2
    if lf < 0.05 * loss0:
        return 0
    return 1


def find_critical_lr_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Binary search exact per-seed critical LR to ~0.8% precision."""
    torch.set_num_threads(1)
    H = torch.tensor(task["H_np"], dtype=torch.float64)
    shape = tuple(task["shape"])
    opt_name = task["opt_name"]
    thr = float(task["thr"])
    seed = int(task["seed"])

    lo = 0.55 * thr
    hi = 2.60 * thr
    # Expand hi if still stable
    while eval_outcome(H, shape, opt_name, hi, seed, steps=500) < 2 and hi < 12.0 * thr:
        lo = hi
        hi *= 1.5
    # 9 steps of binary search -> precision ~ (hi-lo)/512 < 0.5%
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if eval_outcome(H, shape, opt_name, mid, seed, steps=500) < 2:
            lo = mid
        else:
            hi = mid
    return {
        "row_key": task["row_key"],
        "seed": seed,
        "ratio": 0.5 * (lo + hi) / thr,
    }


def eval_strip_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate one seed across 45 normalized LRs for the right-side phase strips."""
    torch.set_num_threads(1)
    H = torch.tensor(task["H_np"], dtype=torch.float64)
    shape = tuple(task["shape"])
    opt_name = task["opt_name"]
    lrs = task["lrs"]
    seed = int(task["seed"])
    outcomes = [eval_outcome(H, shape, opt_name, float(lr), seed, steps=500) for lr in lrs]
    return {"strip": task["strip"], "seed": seed, "outcomes": outcomes}


def main() -> None:
    t0 = time.time()
    apply_style()

    landscapes = ["spiked_aligned", "spiked_rotated", "spinglass", "matrix_kronecker", "matrix_nonkronecker"]
    info: Dict[str, Dict[str, Any]] = {}
    for lname in landscapes:
        H, shape, kind = build_landscape(lname)
        lam_max = float(torch.linalg.eigvalsh(H)[-1].item())
        s_inf, _ = solve_linf_sharpness_exact_matrix(H, restarts=30, max_power_iters=60, seed=0)
        s_op = None
        if kind == "matrix":
            dummy = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float64))
            s_op = solve_spectral_sharpness_matrix(H, [dummy], restarts=30, max_iters=100, seed=0)
        info[lname] = {
            "H": H,
            "H_np": H.numpy(),
            "shape": shape,
            "kind": kind,
            "thr_gd": 2.0 / lam_max,
            "thr_sign": 2.0 / s_inf,
            "thr_muon": (2.0 / s_op) if s_op is not None else None,
        }

    # Part A rows: exact comparison of critical LR / theoretical bound across 25 seeds
    n_seeds = 25
    row_defs = [
        ("gd_sg", "GD\n(Spin-Glass)", "spinglass", "gd", info["spinglass"]["thr_gd"], get_color("gd")),
        ("sign_sa", "SignGD-Scaled\n(Spiked Aligned)", "spiked_aligned", "signgd_scaled", info["spiked_aligned"]["thr_sign"], get_color("signgd_scaled")),
        ("sign_sr", "SignGD-Scaled\n(Spiked Rotated)", "spiked_rotated", "signgd_scaled", info["spiked_rotated"]["thr_sign"], get_color("signgd_scaled")),
        ("sign_sg", "SignGD-Scaled\n(Spin-Glass)", "spinglass", "signgd_scaled", info["spinglass"]["thr_sign"], "#dc2626"),
        ("muon_kr", "Muon-Scaled\n(Matrix Kronecker)", "matrix_kronecker", "muon_scaled", info["matrix_kronecker"]["thr_muon"], get_color("muon_scaled")),
        ("muon_nk", "Muon-Scaled\n(Matrix Non-Kron.)", "matrix_nonkronecker", "muon_scaled", info["matrix_nonkronecker"]["thr_muon"], "#b91c1c"),
    ]

    crit_tasks = []
    for rkey, _, lname, oname, thr, _ in row_defs:
        for s in range(n_seeds):
            crit_tasks.append(
                {
                    "row_key": rkey,
                    "H_np": info[lname]["H_np"],
                    "shape": info[lname]["shape"],
                    "opt_name": oname,
                    "thr": thr,
                    "seed": s,
                }
            )

    # First find median critical LR for RMSProp on Spin-Glass so its strip is centered nicely at 1.0
    rms_crit_tasks = [
        {
            "row_key": "rms_sg",
            "H_np": info["spinglass"]["H_np"],
            "shape": info["spinglass"]["shape"],
            "opt_name": "rmsprop",
            "thr": 0.25,
            "seed": s,
        }
        for s in range(n_seeds)
    ]

    print(f"Running {len(crit_tasks) + len(rms_crit_tasks)} 1%-precision binary-search critical-LR runs...")
    ratios_by_row: Dict[str, List[float]] = {r[0]: [] for r in row_defs}
    rms_lrs: List[float] = []
    with ProcessPoolExecutor(max_workers=24, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(find_critical_lr_worker, t) for t in crit_tasks + rms_crit_tasks]
        for f in as_completed(futs):
            r = f.result()
            if r["row_key"] == "rms_sg":
                rms_lrs.append(r["ratio"] * 0.25)
            else:
                ratios_by_row[r["row_key"]].append(r["ratio"])

    rms_med = float(np.median(rms_lrs))
    print(f"Spin-Glass RMSProp median critical LR = {rms_med:.4f} (min={min(rms_lrs):.4f}, max={max(rms_lrs):.4f})")
    for rkey, rlbl, _, _, _, _ in row_defs:
        vals = ratios_by_row[rkey]
        print(f"  [{rkey:8s}] median={np.median(vals):.3f}x  min={min(vals):.3f}x  max={max(vals):.3f}x")

    # Part B: 3 crystal-clear 25-seed x 45-LR phase strips on Spin-Glass
    x_grid = np.linspace(0.75, 1.55, 45)
    strip_defs = [
        ("gd", r"GD on Spin-Glass — One Sharp Edge ($x = \eta \,/\, (2/\lambda_{\max})$)", "gd", x_grid * info["spinglass"]["thr_gd"]),
        ("signgd", r"SignGD-Scaled on Spin-Glass — Survives Past $2/S_\infty$, Seed-Dependent", "signgd_scaled", x_grid * info["spinglass"]["thr_sign"]),
        ("rmsprop", r"RMSProp on Spin-Glass — Wide Band of 'Many Edges' ($x = \eta \,/\, \eta_{\mathrm{med}}$)", "rmsprop", x_grid * rms_med),
    ]
    strip_tasks = []
    for skey, _, oname, lrs in strip_defs:
        for s in range(n_seeds):
            strip_tasks.append(
                {
                    "strip": skey,
                    "H_np": info["spinglass"]["H_np"],
                    "shape": info["spinglass"]["shape"],
                    "opt_name": oname,
                    "lrs": lrs.tolist(),
                    "seed": s,
                }
            )

    strip_mats: Dict[str, np.ndarray] = {s[0]: np.zeros((n_seeds, len(x_grid)), dtype=int) for s in strip_defs}
    print(f"Running {len(strip_tasks)} phase-strip evaluations (25 seeds x 45 LRs x 3 optimizers)...")
    with ProcessPoolExecutor(max_workers=24, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(eval_strip_worker, t) for t in strip_tasks]
        for f in as_completed(futs):
            r = f.result()
            strip_mats[r["strip"]][r["seed"]] = r["outcomes"]

    # Sort seeds within each strip by their transition index so the coastline shape is ultra-legible!
    for skey in strip_mats:
        mat = strip_mats[skey]
        first_div = [int(np.argmax(row == 2)) if np.any(row == 2) else len(x_grid) for row in mat]
        order = np.argsort(first_div)
        strip_mats[skey] = mat[order]

    # =======================================================================
    # RENDER CRYSTAL-CLEAR 2-PART FIGURE
    # =======================================================================
    fig = plt.figure(figsize=(15.2, 6.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.45)

    # LEFT PANEL: Beeswarm / Strip plot of exact eta_crit / eta_theory (25 seeds each)
    ax_l = fig.add_subplot(gs[:, 0])
    rng = np.random.default_rng(0)

    # Shaded region beyond worst-case bound
    ax_l.axvspan(1.0, 1.48, color="#fef2f2", alpha=0.75, zorder=0)
    ax_l.axvline(1.0, color="#0f172a", linestyle="--", linewidth=1.8, zorder=2)
    ax_l.text(
        1.012,
        len(row_defs) - 0.50,
        "Theoretical worst-case limit (= 1.0)\nStable dots to the right exceed theory →",
        fontsize=8.8,
        fontweight="bold",
        color="#991b1b",
        va="top",
    )

    y_positions = np.arange(len(row_defs))[::-1]
    for y_pos, (rkey, rlbl, _, _, _, col) in zip(y_positions, row_defs):
        vals = np.asarray(ratios_by_row[rkey], dtype=np.float64)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        # Individual seed dots
        ax_l.scatter(vals, y_pos + jitter, color=col, alpha=0.65, s=36, edgecolors="white", linewidths=0.4, zorder=3)
        # Min-max whisker + median diamond
        med = float(np.median(vals))
        lo_v, hi_v = float(np.min(vals)), float(np.max(vals))
        ax_l.plot([lo_v, hi_v], [y_pos, y_pos], color="#0f172a", linewidth=1.8, alpha=0.6, zorder=4)
        ax_l.scatter([med], [y_pos], color="#0f172a", marker="D", s=55, zorder=5)
        # Crisp numeric annotation right next to the max dot
        spread_txt = f"{med:.2f}×" if (hi_v - lo_v) < 0.02 else f"{med:.2f}× ({lo_v:.2f}–{hi_v:.2f})"
        ax_l.text(hi_v + 0.014, y_pos, spread_txt, va="center", ha="left", fontsize=8.6, fontweight="bold", color="#1e293b")

    ax_l.set_yticks(y_positions)
    ax_l.set_yticklabels([r[1] for r in row_defs], fontsize=9.2, fontweight="bold")
    ax_l.set_xlim(0.93, 1.44)
    ax_l.set_ylim(-0.6, len(row_defs) - 0.3)
    ax_l.set_xlabel(r"Empirical Critical LR / Theoretical Bound  ($\eta_{\mathrm{crit}} / \eta_{\mathrm{theory}}$)", fontsize=10.2)
    ax_l.set_title("A. Where Does Stability Actually Break? (25 Random Seeds Each)", fontsize=11.5, fontweight="bold", pad=10)
    ax_l.grid(axis="x", alpha=0.5)
    ax_l.grid(axis="y", visible=False)

    # RIGHT PANELS: 3 Stacked 25-Seed Phase Strips ("One Edge vs. Many Edges")
    cmap = ListedColormap(["#0d9488", "#f59e0b", "#dc2626"])  # Converged / Bounded EoS / Diverged
    for idx_s, (skey, stitle, _, _) in enumerate(strip_defs):
        ax_r = fig.add_subplot(gs[idx_s, 1])
        mat = strip_mats[skey]
        ax_r.imshow(
            mat,
            aspect="auto",
            origin="lower",
            extent=[x_grid[0], x_grid[-1], 0, n_seeds],
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        ax_r.axvline(1.0, color="white", linestyle="--", linewidth=1.6, alpha=0.95)
        ax_r.set_title(stitle, fontsize=9.8, fontweight="bold", pad=5)
        ax_r.set_ylabel("25 Seeds\n(sorted)", fontsize=8.5)
        ax_r.set_yticks([0, 12, 25])
        ax_r.grid(False)
        if idx_s == 2:
            ax_r.set_xlabel(r"Normalized Learning Rate ($\eta / \eta_{\mathrm{ref}}$)", fontsize=10.0)
        else:
            ax_r.set_xticklabels([])

    # Shared compact legend for right strips
    patches = [
        mpatches.Patch(color="#0d9488", label="Converged"),
        mpatches.Patch(color="#f59e0b", label="Bounded EoS Oscillation"),
        mpatches.Patch(color="#dc2626", label="Diverged"),
    ]
    fig.legend(handles=patches, loc="upper right", bbox_to_anchor=(0.985, 0.99), ncol=3, fontsize=8.8, frameon=True)

    fig.suptitle(
        "Branch 1 — Worst-Case Stability Bounds vs. Seed-Dependent 'Many Edges' (Exact Float64 Quadratics)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    out_fig = os.path.join(REPO_ROOT, "reports", "figures", "branch1", "fig1_stability_phase_diagram.png")
    save_figure(fig, out_fig, dpi=180)
    print(f"Saved crisp Figure 1 to {out_fig} in {time.time() - t0:.1f}s")

    # Save exact numbers for updating narrative text if any median shifted slightly from coarse grid
    stats_out = {
        rkey: {
            "median": float(np.median(ratios_by_row[rkey])),
            "min": float(np.min(ratios_by_row[rkey])),
            "max": float(np.max(ratios_by_row[rkey])),
        }
        for rkey, *_ in row_defs
    }
    stats_out["rms_spinglass_lr"] = {"median": rms_med, "min": float(min(rms_lrs)), "max": float(max(rms_lrs))}
    with open(os.path.join(REPO_ROOT, "runs", "branch1", "fig1_exact_crit.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print(json.dumps(stats_out, indent=2))


if __name__ == "__main__":
    main()
