"""Unit tests for src/sharpness.py: P^{-1/2} symmetry, sqrt identity, and worst-case solvers."""

import itertools
import torch
import torch.nn as nn
import pytest

from src.hessian import flatten_tensors, unflatten_like
from src.models import (
    MatrixQuadratic,
    make_kronecker_matrix_quadratic,
    make_spinglass_quadratic_H,
)
from src.optimizers import OptimizerConfig, PreconditionedOptimizer
from src.sharpness import (
    exact_preconditioned_spectrum,
    solve_linf_sdp_upper_bound,
    solve_linf_sharpness_exact_matrix,
    solve_spectral_sharpness_matrix,
)


@pytest.mark.parametrize(
    "opt_name",
    ["rmsprop", "shampoo_1s_left", "shampoo_1s_right", "shampoo_2s", "soap"],
)
def test_preconditioner_sqrt_and_symmetry(opt_name: str):
    torch.manual_seed(11)
    p = nn.Parameter(torch.randn(5, 7, dtype=torch.float64))
    opt = PreconditionedOptimizer(
        [p], OptimizerConfig(name=opt_name, lr=0.05, beta1=0.0, beta2=0.9, eps=1e-10)
    )
    # Run 3 synthetic steps to build nontrivial preconditioner state
    for s in range(3):
        g = torch.randn(5, 7, dtype=torch.float64)
        opt.prepare_update([g])

    # 1. Verify P^{-1/2}(P^{-1/2}(V)) == P^{-1}(V)
    V = torch.randn(5, 7, dtype=torch.float64)
    p_inv_v = opt.apply_precond_inv([V])[0]
    p_half_twice = opt.apply_precond_inv_sqrt(opt.apply_precond_inv_sqrt([V]))[0]
    rel_err = torch.linalg.norm(p_half_twice - p_inv_v) / torch.linalg.norm(p_inv_v)
    assert rel_err < 1e-10, f"{opt_name}: sqrt identity error {rel_err}"

    # 2. Verify symmetry of A(V) = P^{-1/2}(H[P^{-1/2}(V)])
    d = p.numel()
    M = torch.randn(d, d, dtype=torch.float64)
    H = 0.5 * (M + M.T)

    def apply_A(vec: torch.Tensor) -> torch.Tensor:
        v1 = opt.apply_precond_inv_sqrt([vec])[0].reshape(-1)
        hv = (H @ v1).reshape(p.shape)
        return opt.apply_precond_inv_sqrt([hv])[0]

    X = torch.randn(5, 7, dtype=torch.float64)
    Y = torch.randn(5, 7, dtype=torch.float64)
    lhs = float(torch.sum(X * apply_A(Y)).item())
    rhs = float(torch.sum(apply_A(X) * Y).item())
    assert abs(lhs - rhs) < 1e-10, f"{opt_name}: symmetry error {abs(lhs - rhs)}"

    # 3. Verify exact_preconditioned_spectrum runs cleanly and yields real eigenvalues
    evals, _ = exact_preconditioned_spectrum(H, opt.apply_precond_inv_sqrt, [p])
    assert evals.shape == (d,)
    assert torch.all(torch.isfinite(evals))


def test_linf_solver_and_sdp_upper_bound_on_small_spinglass():
    d = 10
    H = make_spinglass_quadratic_H(d=d, lambda_min=0.05, seed=3)
    # Exact brute-force optimum over all 2^10 = 1024 corners
    H_np = H.numpy()
    best_exact = -float("inf")
    for bits in itertools.product([-1.0, 1.0], repeat=d):
        v = torch.tensor(bits, dtype=torch.float64)
        val = float(torch.dot(v, H @ v).item())
        if val > best_exact:
            best_exact = val

    s_est, v_est = solve_linf_sharpness_exact_matrix(H, restarts=20, seed=0)
    sdp_ub = solve_linf_sdp_upper_bound(H)

    assert abs(s_est - best_exact) / best_exact < 1e-6
    assert sdp_ub >= best_exact - 1e-8
    # SDP bound should be tighter than naive d * lambda_max(H)
    naive_ub = d * float(torch.linalg.eigvalsh(H)[-1].item())
    assert sdp_ub <= naive_ub + 1e-8


def test_spectral_sharpness_matches_exact_kronecker_optimum():
    # For H = A \otimes B (PSD A, B), sup_{||V||_op <= 1} <V, A V B> = sum_i lam_i(A) * lam_i(B)
    A_list, B_list, _ = make_kronecker_matrix_quadratic(m=6, n=6, seed=7)
    model = MatrixQuadratic(A_list, B_list, seed=0)
    H = model.exact_hessian()
    lam_A = torch.flip(torch.linalg.eigvalsh(A_list[0]), dims=[0])
    lam_B = torch.flip(torch.linalg.eigvalsh(B_list[0]), dims=[0])
    exact_opt = float(torch.sum(lam_A * lam_B).item())

    s_op = solve_spectral_sharpness_matrix(H, list(model.parameters()), restarts=20, max_iters=100, seed=0)
    assert abs(s_op - exact_opt) / exact_opt < 1e-4
