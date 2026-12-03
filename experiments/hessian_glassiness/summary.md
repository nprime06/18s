## In-training sign-GD EoS (n=48 runs with eta*kappa(sign g)/2 > 0.9; averaged over the 2 cycle points)
eta*kappa(sign g)/2: median 0.993, range 0.915-1.023
gap = S_inf/kappa(sign g) - 1: median 0.074, IQR 0.038-0.116, range 0.008-0.237
eta*S_hi/2 (SDP upper bound): median 1.185

| predictor | Pearson r | Spearman rho |
|---|---|---|
| G_spec_k1 | 0.08 | 0.19 |
| G_spec_k3 | 0.07 | 0.17 |
| G_spec_k10 | 0.15 | 0.31 |
| G_spec_kout | 0.10 | 0.15 |
| G_round_k1 | 0.27 | 0.37 |
| G_round_kout | 0.35 | 0.37 |
| sdp_gap | 0.10 | 0.23 |
| E_med_gap | -0.10 | -0.16 |
| E_min_gap | 0.13 | 0.07 |
| q_top10 | 0.32 | 0.30 |
| q_mean | 0.29 | 0.32 |
| n_uniq_frac | 0.01 | -0.01 |
| p_hit_best | 0.24 | 0.13 |
| Sinf_over_plam1 | 0.16 | 0.18 |
| sum_abs_diag_frac | 0.30 | 0.35 |
| negmass | 0.44 | 0.47 |
| q_g | -0.66 | -0.68 |
| P_rc | 0.39 | 0.45 |

SK-calibrated prediction gap = 0.237*G_spec_k1 -0.048: MAE 0.055, median signed error (obs-pred) -0.008, median pred 0.083

| arch | n | median gap | median G_spec_k1 | median G_round_kout | median sdp_gap |
|---|---|---|---|---|---|
| cnn:2 | 5 | 0.030 | 0.32 | 0.039 | 0.038 |
| cnn:4 | 5 | 0.046 | 0.20 | 0.059 | 0.089 |
| mlp-gelu:16 | 5 | 0.053 | 0.52 | 0.050 | 0.085 |
| mlp-relu:16 | 5 | 0.032 | 0.48 | 0.043 | 0.055 |
| mlp-tanh:12-12 | 6 | 0.085 | 0.54 | 0.078 | 0.159 |
| mlp-tanh:16 | 5 | 0.050 | 0.70 | 0.071 | 0.142 |
| mlp-tanh:32 | 6 | 0.055 | 0.84 | 0.098 | 0.211 |
| mlp-tanh:8 | 4 | 0.150 | 0.54 | 0.055 | 0.075 |
| teacher:16 | 3 | 0.134 | 0.48 | 0.164 | 0.111 |
| teacher:8 | 4 | 0.117 | 0.75 | 0.161 | 0.097 |

| step size f | n | median gap |
|---|---|---|
| 0.5 | 10 | 0.051 |
| 0.7 | 19 | 0.046 |
| 0.9 | 19 | 0.107 |

## Frozen-quadratic sign descent on H_+ (all 317 checkpoints)
r_c-1 vs G_spec_k1(H_+): Pearson 0.17, Spearman 0.19; SK-line MAE 0.057; median r_c-1 0.022
r_c-1 vs S_inf/kappa(diverging sign pattern)-1: Pearson 0.66, median abs diff 0.022
  r_c-1 vs P_G_round_kout: Pearson 0.18, Spearman 0.24
  r_c-1 vs P_E_med_gap: Pearson -0.27, Spearman -0.27
  r_c-1 vs P_q_top10: Pearson 0.18, Spearman 0.12
  r_c-1 vs P_n_uniq_frac: Pearson 0.18, Spearman 0.29
  r_c-1 vs P_G_spec_kout: Pearson 0.36, Spearman 0.35

| checkpoint | n | median G_spec_k1 | median G_round_kout | median sdp_gap | median frozen r_c-1 |
|---|---|---|---|---|---|
| init | 77 | 0.53 | 0.073 | 0.126 | 0.040 |
| mid0.25 | 11 | 0.51 | 0.051 | 0.085 | 0.022 |
| onset | 53 | 0.53 | 0.088 | 0.110 | 0.022 |
| mid0.5 | 11 | 0.56 | 0.082 | 0.073 | 0.022 |
| mid0.75 | 11 | 0.48 | 0.062 | 0.067 | 0.022 |
| last | 77 | 0.53 | 0.062 | 0.092 | 0.022 |
  linf: n=251 median frozen r_c-1 0.022
  gd: n=66 median frozen r_c-1 0.022
