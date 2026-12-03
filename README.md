# 18s: Edge of Stability & Preconditioner Geometry Beyond SGD/Adam

Full-batch deterministic experimental framework investigating Edge of Stability (EoS), preconditioning geometry, oscillation structure, Central Flow ODEs, and implicit bias for Euclidean and non-Euclidean / matrix-preconditioned optimizers (`GD`, `SignGD`, `RMSProp`, `Muon` with exact SVD, `Shampoo-1S`, `Shampoo-2S`, `SOAP`, `Hyperball`).

## Structure
- `src/`: Core optimizers, Tier 1–3 models, exact Hessian & float64 Lanczos HVP, worst-case sharpness & alignment solvers, coupled Central Flow ODE solver, diagnostics, LR bracketing runner, plotting, and HTML report generator.
- `tests/`: Unit tests verifying `Shampoo(beta2=0) == Muon`, `RMSProp(beta2=0) == SignGD`, operator square-root symmetry, exact vs. HVP/Lanczos Hessians, worst-case solvers, and Central Flow ODE accuracy.
- `scripts/`: Reproducible experiment drivers and report builder.
- `reports/`: Lightweight summary JSONs, figures, and self-contained `reports/index.html`.
