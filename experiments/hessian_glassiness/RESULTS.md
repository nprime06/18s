# Does Max-Cut difficulty measure Hessian glassiness in real nets? (2026-12-03)

Status: **empirical** throughout (no proofs). CPU, float64, exact Hessians. 77 training runs, 317 analysed checkpoints, ~1 h on 4 cloud CPUs.

## Question
In spiked SK (`../linf-spin-glass`), the sign-descent gap r_c − 1 = η_c·S∞/2 − 1 tracks the glassy share
G = 1 − λ₁(v₁·s\*)²/S∞ (fit on p ≥ 400: r_c − 1 = 0.237·G − 0.048, r = .88).
Does the same hold for small neural-network Hessians, i.e. is the sign-GD/Max-Cut gap a readout of landscape glassiness?

## Setup
- Optimizer: ℓ∞ steepest descent `w ← w − η‖g‖₁ sign(g)` ("sign GD"), η = f·2/S∞(H₀), f ∈ {.5,.7,.9}, 2 seeds, 3000 steps. Also GD (η = .3·2/λ₁(H₀), 6000 steps) for Hessians along a GD trajectory.
- 11 models, p = 115–690: tanh MLP width 8/16/32, tanh 12-12, ReLU/GELU/linear MLP width 16 (digits, PCA-10, n=256, MSE), 2-/4-channel CNN (8×8 digits), tanh student of a tanh teacher (width 8/16).
- S∞ = max_{s∈{±1}^p} sᵀHs: best of 205 sign-power-iteration + greedy-flip restarts. Check: 3000 restarts raise it by ≤ 0.9% (8 checkpoints). SDP dual upper bound S_hi is 6–21% higher.
- **In-training gap** at sign-GD EoS: S∞(H_t)/κ_t − 1, with κ_t = sign(g_t)ᵀH_t sign(g_t), averaged over the two points of the final 2-cycle. EoS = η κ/2 > 0.9 (48/66 runs; the deep-linear net never reaches EoS).
- **Frozen gap** at every checkpoint: η_c of sign descent on the quadratic H₊ (negative eigs clipped; with them every η diverges), r_c = η_c S∞(H₊)/2, same 49-point grid as the SK sweep (1.7% steps).
- Glassiness metrics: spectral share G_spec(k) = 1 − Σ_{i≤k} λᵢ(vᵢ·s\*)²/S∞ (k = 1, 3, 10, outlier count); rounding gap 1 − (best sign pattern from top-k eigenspace)/S∞; SDP gap S_hi/S∞ − 1; landscape of 1-flip-stable local maxima (unique fraction, overlap q with s\*, energy spread, hit rate of the best).

## Results
1. **Sign GD locks onto κ(sign g), not S∞.** At EoS, η κ(sign g)/2 = 0.993 (median; range .92–1.02). η S∞/2 sits above 1 by 0.8–24% (median 7.4%, IQR 3.8–11.6%). So the ℓ∞ sharpness S∞ overshoots 2/η, and the quantity actually held at 2/η is the sharpness along the current sign pattern. Most runs freeze in an exact period-2 cycle (loss constant to 1e-6).
2. **The gap is not predicted by any glassiness metric** (n = 48 EoS runs):

   | predictor | Pearson | Spearman |
   |---|---|---|
   | G_spec k=1 (the SK variable) | .08 | .19 |
   | G_spec k=10 | .15 | .31 |
   | spike-rounding gap | .35 | .37 |
   | SDP gap | .10 | .23 |
   | unique local optima fraction | .01 | −.01 |
   | overlap of top optima with s\* | .32 | .30 |
   | negative-curvature mass | .44 | .47 |
   | overlap of sign(g) with s\* | −.66 | −.68 |

   The SK line gets the **median** right (predicted 8.3%, observed 7.4%) but has no per-run skill: MAE 5.5% against an observed IQR of 7.8%. The only good predictor, overlap of sign(g) with s\*, restates the gap (how far the locked pattern is from the Max-Cut optimum) rather than explaining it.
3. **Across width the trend is reversed.** For tanh MLPs, width 8 → 16 → 32 makes every glassiness metric rise (G_spec .54 → .70 → .84, SDP gap .08 → .14 → .21), yet the median gap falls (15% → 5% → 5.5%). By architecture, teacher-student nets and tanh-8 have the largest gaps (12–15%), and CNNs and ReLU the smallest (3–5%).
4. **Step size matters more than landscape.** Median gap is 5.1% / 4.6% / 10.7% at f = .5 / .7 / .9.
5. **Frozen quadratic: nets sit far below the SK line.** On H₊, r_c − 1 has median 2.2% at every stage (init 4.0%, onset 2.2%, EoS 2.2%; GD and sign-GD checkpoints alike), even though G_spec ≈ .5, where SK gives ≈ 7%. Correlation with G_spec is .17. r_c does track S∞/κ(diverging pattern) − 1 (r = .66), the same lock mechanism as in item 1.
6. **Over training, glassiness changes little.** Median G_spec stays at .53 from init to EoS. The SDP gap falls from .126 to .092, the rounding gap from .07 to .06, and the frozen r_c − 1 from 4.0% to 2.2%. Training mildly "de-glasses" H but does not move it toward spike-dominated.

## Interpretation (conjectured)
- In SK, the non-spike part of H is unstructured disorder, so G measures how hard the Max-Cut is for a local dynamics. In nets, the non-spike part is structured (Kronecker/diagonal/block). G_spec ≈ .5–.8 does not imply SK-like frustration, and the frozen gap stays near 2% whatever G is.
- The in-training gap (7%) is about 3× the frozen gap (2%) on the same Hessian. It is set by the nonlinear 2-cycle that sign GD settles into (which sign pattern the gradient carries), not by the static Max-Cut landscape. A predictor would have to model which sign pattern the gradient locks onto.
- Net verdict on the hypothesis: **supported in spiked SK, not supported in small nets.** "How well sign GD solves Max-Cut" in nets reflects step size and the gradient's sign pattern, not landscape glassiness.

## Caveats
- Small p (≤ 690), one dataset family, full batch, MSE; 2 seeds per cell.
- S∞ is a lower bound (robust to ≤ 1% with 15× more restarts); gaps measured against S_hi would be ~10 points larger (not re-tested for correlation).
- Frozen test uses H₊; r_c quantized to 1.7% grid; first-divergence only (non-monotone cases not checked).
- The "1–3% gap" seen earlier on real nets is consistent with the frozen gap here (2.2%), not the in-training one.

## Files
`lib.py` (models, exact Hessian, Max-Cut, metrics), `train.py`, `sweep.py` (train/analyze phases), `report.py` → `summary.md`, `gap_vs_glassy.png`, `eos_runs.json`; `robust.py` (S∞ restart check). Raw: `analysis.jsonl` (one row per checkpoint), `sk_results.jsonl` (copy of the spiked-SK sweep for the calibration line). Checkpoints (`runs/`, 30 MB) not committed; regenerate with `python sweep.py train && python sweep.py analyze`.
