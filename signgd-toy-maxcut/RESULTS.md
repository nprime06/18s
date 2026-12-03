# Sign GD at EoS on toy models: is the Max-Cut gap a glassiness meter? (2026-12-03)

Code: `maxcut.py` (exact / SDP / local search), `models.py`, `dyn.py`, `run_all.py` (main sweep), `traj.py` (gap over time), `warmup.py` (path dependence), `analyze.py`, `figure.py`.
Data: `results/*.jsonl`, `results/summary.txt`, figure `results/signgd_maxcut_gap.png`. CPU float64, about 45 min on 4 cloud cores.

## Setup
- Optimizer: ℓ∞ steepest descent, w ← w − η‖g‖₁ sign(g), with η warmed up linearly over the first 40% of steps. Full batch, MSE loss.
- η = 2r/S_min, with r ∈ {1.05, 1.2, 1.4, 1.7, 2, 2.6}. S_min is S∞ at the minimum that a small-η run reaches.
- 25 models from n = 14 to 2400 parameters: diagonal linear nets, deep linear nets (L = 3, 4), matrix factorization (5×4 up to 40×40), teacher–student 2-layer MLPs (tanh, relu), and digits (8×8) MLPs, PCA-MLPs and a small CNN. 345 runs: 3 seeds for n ≤ 24, 2 for medium, 1 for n ≥ 1.6k.
- Measured at the end state, using the Hessian H at the midpoint of the period-2 orbit:
  - The locked sign vector s_lock. It equals sign(g) exactly, and in 85% of runs it is already a fixed point of s ↦ sign(Hs).
  - S∞ = max over sign vectors of sᵀHs. It is exact by split enumeration for n ≤ 24. For larger n it is the best of SPI + greedy (300 starts) and Goemans–Williamson rounding of a Burer–Monteiro SDP, with the SDP dual as an upper bound.
- The gap is gap = 1 − κ(s_lock)/S∞, where κ(s) = sᵀHs.
- A run counts as EoS when ηκ(s_lock)/2 ∈ [.85, 1.15] and the loss has not converged. 161 of 345 runs qualify; 127 diverged and 33 converged.
- Glassiness measures (optimizer-independent, from H alone): the spiked-SK glassy share 1 − λ₁(v₁·s\*)²/S∞, the same with the top 3 eigenvectors, the number of eigenvalues above 0.1·λ₁, the local-search deficit and hit rate, the SDP/S∞ ratio, the top-eigenvector rounding deficit, and the frozen-H static threshold r_c (sign descent on a frozen copy of H, as in the spiked-SK sweep).

## Results
1. **The locked vertex sets the threshold (empirical, strong).** At the end state, the median of ηκ(s_lock)/2 is 1.00–1.01 at every r. Meanwhile ηS∞/2 has median 1.05 (IQR 1.01–1.11). So sign GD stabilizes on a sub-optimal cut, as in spiked-SK.
2. **The EoS state is a frozen exact 2-cycle (proven for the mechanism; empirical that it happens).** Once sign(g) = ±s is constant over the orbit, every step lies along s. The linearization is δ ↦ δ − η s sᵀHδ, which has eigenvalue 1 − ηκ(s) along s and is neutral in the other n−1 directions. So nothing else moves, and the loss stops decreasing. In the runs, the trace of ηκ/2 over the last 1000 steps has an SD of about 1e-16. Over time, s keeps changing while η is still rising (10–50% of coordinates flip per 250 steps), then freezes completely within about 250 steps after the warmup ends (figure, right).
3. **The gap is modest.** Median 0.031 (IQR 0–.088), max about 0.3, with no clear trend in n (Spearman with log n is .27, and the n ≥ 1.6k models sit at .01–.06). For n ≤ 24 (exact S∞), sign GD solves Max-Cut exactly in 38% of EoS runs. The gap grows with η: the median is .004 at r = 1.05 and .05–.06 for r ≥ 1.4.
4. **The static landscape is not glassy.** These Hessians are outlier-dominated, with a median of 11 eigenvalues above 0.1·λ₁. Rounding the top eigenvector and then applying greedy flips lands within 0.4% (median) of the best S∞ found. The frozen-H static threshold has median r_c − 1 = 0.008, versus 0.16–0.22 for spiked-SK at λ = 0. SDP/S∞ is 1.07–1.23.
5. **The hypothesis "gap = glassiness of H" is weakly supported at best (empirical).** Correlations with the gap over 161 runs:

   | measure | Spearman | partial (controls r, log n) | within-model mean |
   |---|---|---|---|
   | spiked-SK glassy share 1 − λ₁(v₁·s\*)²/S∞ | .30 | .13 | .04 |
   | top-3 glassy share | .45 | .37 | .18 |
   | # eigenvalues > 0.1·λ₁ | .42 | .43 | .24 |
   | SDP/S∞ − 1 | .39 | .41 | −.06 |
   | local-search hit-rate deficit | .34 | .26 | .15 |
   | static r_c − 1 (frozen H) | .14 | .17 | .06 |

   The best predictors are how many sharp directions there are (outlier count, top-3 share, SDP gap), not the SK-style glassy share.
6. **The gap depends strongly on the path (empirical).** In 5 models × 2 seeds × 2 r, varying only the warmup length (10/25/60/80% of steps) changes the gap by a median of 6.6 points, with a maximum of 34. Across these 80 runs, the model explains 40% of the gap variance, and model + seed + r explains 68%. Some models are consistently high: digits MLP h8 and digits PCA16-MLP sit at .08–.2. Others are consistently low: the CNN and tanh MLP d20h30 sit at 0–.05.

## Reading
- In spiked-SK the gap is a static property of H: the threshold of sign descent run on a frozen H. In toy nets that static gap is about 1%, because the Hessians are outlier-dominated and their Max-Cut is easy. The dynamical gap of 3–12% instead comes from where the trajectory froze while η (equivalently, sharpness) was still moving.
- **Conjecture:** the dynamical gap measures how many competing sharp sign directions exist when the 2-cycle locks. That fits the outlier count being the best predictor. It is not a measure of spin-glass ruggedness of H.
- So "how well sign GD solves Max-Cut" tracks landscape glassiness only weakly (partial ρ ≈ .13 for the SK measure, .4 for the outlier-count measure), and about half of it is path noise.

## Caveats
- For n > 24, S∞ is a lower bound (best of search and GW), so the gap is underestimated. SDP/S∞ brackets the true value.
- Without the warmup most runs diverge immediately. The warmup is part of the protocol, and result 6 shows it matters.
- At EoS the oscillations are large: median step/‖w‖ = 0.16. The midpoint Hessian is a linearization of a non-small orbit.
- The large tier (n ≥ 1.6k) has 1 seed and 3 values of r. Bigger sweeps belong on the cluster.
