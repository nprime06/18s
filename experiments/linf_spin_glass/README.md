# ℓ∞ / spectral spin-glass thresholds (sign descent vs. Muon)

Labels: **[P]** proven, **[E]** empirical (this folder's data), **[C]** conjectured.
All runs: numpy float64, 4 cloud CPUs, ~25 min total. Big sweeps are meant for the MIT cluster.

## Setup
- **Sign (vector).** H = cI + λuuᵀ + J on ℝᵖ, J GOE with zero diagonal and ‖J‖≈2. Update w ← w − η‖g‖₁ sign(g). S∞ = max_{s∈{±1}ᵖ} sᵀHs. r_c = η_c S∞/2.
- **Muon (matrix).** W ∈ ℝⁿˣⁿ, H = cI + λuuᵀ + J on vec(W) (d = n²), u = vec(U₀)/√k with U₀ a rank-k partial isometry (k = n "full", k = n/4 "quarter": the analogues of flat and sparse spikes). Update W ← W − η‖G‖_* polar(G), with **exact polar (SVD)**. Newton–Schulz (5-step quintic, Muon's coefficients) is run as a comparison. S_op = max_{‖S‖_op≤1} ⟨S,H[S]⟩. r_c = η_c S_op/2. λ\* = 1.62·n/k, where 1.62n is the glassy energy measured at λ=0 (E_glass/n = 1.52, 1.57, 1.61, 1.64 at n = 8, 12, 16, 32).
- η_c is the first divergence on a geometric η scan. The sign scan has 49 points over 0.7–1.6×2/S (1.7% steps; 33 points over 0.8–1.5 for p ≥ 1600). The Muon scan has 33 points over 0.8–1.6 (2.2% steps). T = 2000 steps (1500 for p ≥ 1600).
- c = 3 is the main setting (H is PSD in all 1230 c=3 runs). c = 2 (the 2 Dec sweep) leaves H indefinite in 5–10% of small-p runs; see the caveat below.
- Code: `sign_sweep/sweep.py` (2 Dec, 720 runs), `sign_sweep/sign_sweep_ext.py` (1476 runs), `muon/muon_sweep.py` (588 runs, c=3 and c=2), `muon/muon_lib.py`. Tables: `python analyze.py` → `summary.txt`.

## Theory
1. **[P] Stability floor.** For PSD H and η < 2/S∞, the loss strictly decreases under sign descent: L(w⁺) ≤ L − η‖g‖₁²(1 − ηS∞/2). The same holds for scaled Muon with S_op, using ⟨G, ‖G‖_*P⟩ = ‖G‖_*² and ⟨P,H[P]⟩ ≤ S_op. So r_c ≥ 1. Consistent with the data: **0 of 702** PSD runs with exact S∞ (p ≤ 24) have r_c < 1, and all 13 runs with r_c < 1 have λ_min(H) < 0.
2. **[P] Ray lock.** If s = sign(Hs), then w = a·s maps to a(1−ηκ)s with κ = sᵀHs, which is a period-2 ray that blows up for η > 2/κ(s). Likewise, if S = msign(H[S]), then W = a·S maps to a(1−ηκ)S with κ = ⟨S,H[S]⟩.
3. **[P, first order] Transverse stability of the ray.** Write W = a(S+ρ) with ρ ⟂ S. Then ρ⁺ = (I − ηκ·DH)ρ/(1−ηκ), where D is the derivative of polar at H[S]. D is self-adjoint PSD, so for PSD H the eigenvalues μ of DH are real and ≥ 0.
   - Sign: D = 0, so the multiplier is 1/(1−ηκ). **A sign ray attracts exactly when it is unstable (ηκ > 2)**, so divergence occurs at the first reachable lock threshold.
   - Polar: for ηκ > 2 the ray attracts iff μ_max < 1, and the contraction just above threshold is |2μ−1|. **[E]** For the diverging fixed points, μ_max lies in [0.33, 1.02] (97.6% below 1, n ≤ 16), and is typically 0.9–0.98 at λ=0. The lock is therefore only weakly attracting.
   - **[C]** μ_max < 1 ⟺ S is a strict second-order local max of κ on O(n).

## Results
**Lock mechanism (the main contrast)**

| | sign, c=3 (936 runs) | Muon exact polar, c=3 (294) | Muon + NS (294) |
|---|---|---|---|
| divergence is period-2 (cos(w_{t+1},w_t) < −.99) | 100% | 100% | 0.3% |
| locked direction is a fixed point | 100% (s = sign(Hs)) | resid ≤ .02 (median 0) | resid median .023 |
| κ(locked)/S∞ or S_op, median | **0.94** (0.98 at p=16 → 0.82 at p=3200) | **0.9996** | — |
| η_c·κ(locked)/2, median | **1.02** | **1.035** (1.015 at n≤6 → 1.04 at n≥8) | — |

- **[E] Sign:** the gap comes from locking onto a *weaker* pattern. Divergence happens at that pattern's own threshold (to within the grid).
- **[E] Muon (exact polar):** the gap comes from *overshoot*. Polar descent locks onto msign(H[S]) at (or near) the ground state, but diverges only 3–4% past that state's threshold. This is consistent with weak transverse attraction (μ ≈ 1, item 3). The O(n) landscape is also much less glassy: random-restart polar power iteration reaches 0.98 of the best value at n = 32 (0.90 at n=4), versus 0.89–0.92 for sign at p = 64–200.
- **[E] Newton–Schulz breaks the lock.** It never settles into a period-2 ray (0.3%), its r_c is 9% higher in the median and noisier (up to 1.44), and 7 of 294 runs diverge *below* 2/S_op (r_c down to 0.95, at large-λ quarter rank). This is expected, because NS outputs have singular values up to ~1.2, so the floor in item 1 does not apply.

**Median r_c, Muon exact polar, c = 3** (rows n; columns λ/λ\* = 0, .5, 1, 1.5, 2, 3, 5)

| n | full rank | quarter rank |
|---|---|---|
| 4 | 1.015 1.015 1.015 1.015 1.015 1.060 1.083 | 1.015 ×7 |
| 8 | 1.037 1.083 1.060 1.107 1.083 1.037 1.037 | 1.037 1.060 1.060 1.015 1.037 1.037 1.037 |
| 16 | 1.083 1.083 1.107 1.156 1.015 1.015 1.015 | 1.083 1.060 1.060 1.037 1.037 1.037 1.015 |
| 32 | 1.083 1.083 1.156 1.037 1.015 1.015 1.015 | 1.083 1.083 1.060 1.037 1.037 1.015 1.015 |

(1.015 is the first grid point above 1, so it means r_c ∈ (0.993, 1.015].)
- **[E]** The Muon gap is about half the sign gap at λ=0 (1.08 vs 1.19–1.23) and saturates by n ≈ 16. The full-rank spike gives a peak just above λ\* (1.11–1.16), then the gap closes to ≤1.5% for λ ≥ 2λ\*. **The low-rank spike closes its gap too** (1.015 at 5λ\*). This differs from sparse sign spikes, whose gap persists (quarter: 1.06–1.08 at 5λ\*).
- **[E]** In Muon, r_c−1 tracks the glassy share less tightly than in sign (corr .41 vs .52 at c=3). Median r_c−1 by glassy share (.2–.4 / .4–.6 / .6–.8 / .8–1): Muon .015 / .015 / .037 / .060; sign .040 / .058 / .095 / .134.

**Sign descent, smaller and larger p (c = 3, median r_c)**

| p | λ=0 | flat at 1.25λ\* | flat at 5λ\* | quarter at 5λ\* |
|---|---|---|---|---|
| 16 (exact S∞) | 1.03–1.06 | 1.05 | 1.01 | 1.05 |
| 24 (exact S∞) | 1.08–1.10 | 1.10 | 1.02 | 1.05 |
| 50 | 1.11–1.16 | 1.18 | 1.005 | 1.06 |
| 100 | 1.15–1.19 | 1.23 | 1.02 | 1.08 |
| 200 | 1.18–1.19 | 1.29 | 1.005 | 1.06 |
| 1600 (2 seeds) | 1.23 | 1.36 | 1.01 | 1.06 |
| 3200 (2 seeds) | 1.23 | 1.36 | 1.01 | — |

- **[E] Revision of 2 Dec finding 1 ("no p-dependence").** That holds only at the plateau. The gap grows from about 4% (p=16) to about 20% (p=200), and is about 23% at p = 1600–3200. The flat-spike peak at 1.25λ\* keeps *sharpening* with p (1.23 → 1.29 → 1.36). Far from λ\*, the curves still collapse.
- **[E]** Exact S∞ at p ≤ 24 confirms that the small gaps are real, not lower-bound artefacts.
- **[C]** The λ=0 gap converges to ≈1.23–1.25 as p → ∞. The SDP bracket at p ≤ 400 (1.33, from 2 Dec) is an upper bound on it.

## Caveats
- **[E] c = 2 is marginal.** In 31 of 540 small-p runs λ_min(H) < 0. Those runs diverge by a monotone drift (cos ≈ +1, not period-2), with median r_c 0.94. This explains the r_c < 1 runs in the 2 Dec sweep. The medians at p ≥ 100 barely move between c=2 and c=3, but new runs should use c ≥ 3.
- S_op is a lower bound (polar power iteration with 60+ restarts). Its dual bound min_Λ n·λmax(H − Λ⊗I) + tr Λ is 3–7% higher at n ≤ 16, so the bracket is not closed.
- This is the *scaled* (steepest-descent) Muon. Practical Muon uses η·polar(G) without ‖G‖_*, and it self-regulates rather than diverging, so these thresholds apply to it only through the effective step η‖G‖_*.
- The grid quantizes r_c into 1.7–2.2% steps. p ≥ 1600 has 2 seeds per cell.

## Next (cluster)
- Close the S_op bracket (a Burer–Monteiro / SDP relaxation over O(n)).
- Muon at n = 64–128 with a structured J (Kronecker plus noise) to avoid the dense d×d H.
- Sign at p = 6400+ to pin the λ=0 limit.
- Test the μ_max(DH) ↔ local-max conjecture, and measure the basin size of the ground-state ray versus μ.
