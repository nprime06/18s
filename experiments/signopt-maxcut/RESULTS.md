# Sign-family optimizers as implicit Max-Cut solvers (2026-12-03)

Status labels: **[proven]** means a short derivation, **[empirical]** means it was measured here, and **[conj]** means a conjecture.
Code: `lib.py` (instances, heuristics, optimizers), `sweep.py` (spiked SK), `toy_hess.py` (toy-network Hessians), `summarize.py` → `summary.txt` (all tables), `plot.py` → `results/maxcut_quality.png`.
Runtime: about 45 min on 4 cloud CPUs, float64.

## Setup
- **Objective.** L(w) = ½wᵀHw. Max-Cut here means S∞ = max_{s∈{±1}^p} sᵀHs. For an ℓ∞-steepest step w ← w − η‖g‖₁ d with d = sign(g), a pattern s = sign(Hs) gives w ↦ (1 − ηκ(s))w with κ(s) = sᵀHs. It diverges iff ηκ(s) > 2 **[proven]**. The η at which an optimizer first diverges therefore reveals the best pattern it locks onto.
- **Optimizers.** Every optimizer is written in the same degree-1 homogeneous form, step = η·‖signal‖₁·direction. That covers signGD, signSGD with relative Gaussian gradient noise σ (the step scale comes from the clean gradient, only the sign is noisy) or annealed σ:.5→0, heavy ball (HB) on the ℓ∞ step, Signum (EMA momentum, sign(m)), Lion, and Adam with relative ε = 1e-8.
- **Edge constants E.** Each optimizer's E is calibrated on an easy instance (spike 20λ\*). The calibrated values match the linearisation at z = −1 **[proven, then checked to under 1%]**: signGD 2.01, HB 2(1+β), Signum 2(1+β)/(1−β) (6.0 and 38.1), and Lion 2/[(1−β₁) − β₁(1−β₂)/(1+β₂)] (21.0 and 4.03). Adam is empirical: 55 for β₁ = .9 and 2.07 for β₁ = 0.
- **Metrics.** q_dir = κ(sign w at first divergence)/S_ref, which is the cut it actually found. q_thr = E/(η_c·S_ref), which is the cut implied by the threshold. flip is the fraction of coordinates whose sign flips between the last two steps; it is about 1 for period-2 lock-in. S_ref is the best pattern from any method; SA (2000 sweeps) almost always gives it.
- **Instances.** H = 2I + λuuᵀ + J with J GOE. The spike u is flat or ¼-sparse, λ/λ\* ∈ {0, .75, 1.25, 2, 5}, p ∈ {100, 300, 1000}, 3 seeds, 90 instances. The toy model is a 433-parameter tanh MLP (8-16-16-1) on random-teacher data with n ∈ {16, 64, 256, 1024}. Its Gauss–Newton matrix is taken at init and after training, scaled to unit mean diagonal, 16 matrices.

## Results
**1. The lock-in picture holds for signGD, Lion, Adam, and small momentum or small noise [empirical].** For these, flip ≈ 1.0 at divergence and q_thr ≈ q_dir within about 3% (Adam's agreement is looser). The optimizer diverges exactly when η·κ(found pattern) crosses its edge.

**2. On pure SK, signGD is a mediocre Max-Cut solver [empirical].** Medians of κ/S_ref at p = 1000:

| method | κ/S_ref | method | κ/S_ref |
|---|---|---|---|
| SA, 200 sweeps, 1 run | .99 | signSGD σ=.3 | .93 |
| greedy flips, 1 start | .96 | Adam β₁=0 (RMSprop-like) | .92 |
| GW, 1 rounding | .93 | HB / Signum β=.3 | .90 / .89 |
| SPI from top eigvec | .93 | signGD, Lion | .84 |
| SPI, 1 random start | .64 | Adam β₁=.9 | .73 |

SignGD's gap grows slowly with p: .88, .86 and .84 at p = 100, 300 and 1000. These q values are 1/r_c in the earlier sweep's notation, so q = .84 is r_c ≈ 1.19, consistent with `linf-spin-glass/RESULTS.md`.

**3. The cut gap tracks glassiness [empirical].** SignGD's gap 1 − q falls from .12–.16 at glassy share 1 to 0 at λ ≥ 2λ\* for the flat spike. For the sparse spike it stays at .03–.05 even at 5λ\*. Across all 106 instances, Spearman(gap, glassy share) = .82; Lion gives .79 and HB β=.3 gives .77. Spearman(gap, gap of 1-start greedy) = .62, so the gap measures roughly what a local-search heuristic finds hard. That supports Sour's hypothesis on SK.

**4. Noise acts like annealing only when it is weak, and it does not move the threshold [empirical].** With σ = .2–.3, the found cut improves from .84 to .93 at p = 1000, but q_thr stays at .83–.84. Noise raises the effective edge on glassy instances by about as much as it improves the pattern, so η_c does not change. With σ ≥ .5, lock-in breaks (flip .2–.8), the found cut collapses to .3–.8, and divergence comes from noise rather than from a pattern. Annealing σ:.5→0 recovers plain signGD's threshold, with at most a small pattern gain (.86 vs .84). In spike-dominated instances noise hurts: .97 → .88 at 5λ\* sparse.

**5. Momentum has a lock-in cliff, and its location depends on glassiness [empirical].**

| setting | β ≤ .3 | β = .5 | β = .9 |
|---|---|---|---|
| glassy SK (λ ≤ .75λ\*), HB | locks, q .89–.93, slightly better than signGD | lock-in breaks, flip .4–.5, q_thr 1.1, q_dir about .5 | breaks, divergence at about 1/2.8 of the lock-in edge |
| spike-dominated SK, HB | locks | locks | breaks |
| toy GGN, HB | locks | locks | breaks |

Signum behaves the same at β = .9. When lock-in breaks, the divergence is not period-2 and the pattern is uninformative. So momentum stops acting as a Max-Cut solver at a β that falls as the landscape gets glassier. **[conj]** This is the quadratic shadow of the network momentum cliff (.9–.95): Neimark–Sacker-type complex modes overtake the z = −1 lock-in.

**6. Lion ≈ signGD and Adam β₁ = .9 is the worst lock-in solver [empirical].** On glassy SK, Lion matches signGD to within .01–.03 for both (β₁, β₂) settings. Adam with β₁ = 0 finds better patterns (.92) but has a lower q_thr (.77): its per-coordinate magnitudes are not saturated, so it locks less sharply. Adam with β₁ = .9 finds .73. Some Adam cells did not diverge inside the grid and are shown as nan in `summary.txt`.

**7. Toy-network Hessians are not glassy, and every lock-in optimizer solves their Max-Cut exactly [empirical].** SignGD, Lion, HB with β ≤ .5 and Signum with β ≤ .3 reach q = 1.00 on all 16 GGNs, at both init and trained, for every n. The effective rank is only 5–9 for any n, so the GGN is a low-rank Max-Cut and best-of-20 SPI also hits S_ref. The "glassy share" proxy (.2–.67 here) does not capture this; effective rank does. Only noise and β = .9 degrade results on toys: sign noise with σ = .1 already lowers q_dir to .84. **[conj]** The ℓ∞ sharpness at EoS equals S∞ for small networks, and glassiness, with r_c > 1, needs high-rank Hessians (large n with a wide bulk), as in SK.

## Caveats
- The divergence-based η_c is non-monotone in 42 of the 90 signGD scans, and r_c uses the first divergence. One instance (p=300, sparse, 2λ\*, seed 0) diverged without lock-in (flip 0, q_dir .10); it is the outlier in the figure.
- S_ref is a lower bound on S∞. SDP/S_ref is 1.07–1.11 on pure SK, which is the usual SDP gap and does not show that the reference is poor.
- Noise is an isotropic relative-Gaussian model, not real minibatch structure. The toy models use the GGN only, from one architecture.
- An exploratory EoS-dynamics run on toy nets (`toy.py`, `results/toy_m6.jsonl`) was inconclusive. Starting at 1.5× the edge diverges for most optimizers. Where it stabilised (signGD on the MLP), ηS∞/2 settled at 0.998 with κ(s_lock) = S∞. That fits result 7, but the run is not used for any claim.
