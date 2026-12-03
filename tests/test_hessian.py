"""Unit tests for src/hessian.py verifying HVP, Lanczos, and analytical Hessians."""

import torch
import pytest

from src.hessian import (
    HVPOperator,
    compute_exact_hessian,
    flatten_tensors,
    lanczos_top_k,
    unflatten_like,
)
from src.models import (
    DeepLinearMF,
    MatrixQuadratic,
    TeacherStudentTanhMLP,
    make_nonkronecker_matrix_quadratic,
    make_teacher_student_data,
)


def test_deep_linear_analytical_hessian_matches_autograd():
    model = DeepLinearMF(dim=4, rank=2, seed=0)
    params = list(model.parameters())
    H_auto = compute_exact_hessian(model, params)
    H_anal = model.exact_hessian()
    assert torch.max(torch.abs(H_auto - H_anal)).item() < 1e-12


def test_matrix_quadratic_analytical_hessian_matches_autograd():
    A_list, B_list, E = make_nonkronecker_matrix_quadratic(m=4, n=4, rank_terms=3, seed=5)
    model = MatrixQuadratic(A_list, B_list, E_frust=E, seed=2)
    params = list(model.parameters())
    H_auto = compute_exact_hessian(model, params)
    H_anal = model.exact_hessian()
    assert torch.max(torch.abs(H_auto - H_anal)).item() < 1e-12


def test_hvp_and_lanczos_match_exact_hessian():
    X, Y = make_teacher_student_data(n_samples=32, d_in=6, d_hid=8, d_out=4, seed=0)
    model = TeacherStudentTanhMLP(d_in=6, d_hid=8, d_out=4, seed=1)
    params = list(model.parameters())
    loss_fn = lambda: 0.5 * torch.mean((model(X) - Y) ** 2)

    H_exact = compute_exact_hessian(loss_fn, params)
    evals_exact = torch.flip(torch.linalg.eigvalsh(H_exact), dims=[0])

    # Check HVP matches H @ v
    torch.manual_seed(7)
    v = torch.randn(H_exact.shape[0], dtype=torch.float64)
    op = HVPOperator(loss_fn, params)
    try:
        hv_op = op.hvp_flat(v)
        hv_ref = H_exact @ v
        assert torch.linalg.norm(hv_op - hv_ref) / torch.linalg.norm(hv_ref) < 1e-10

        # Check Lanczos top-10 eigenvalues match exact eigvalsh
        evals_lanc, evecs_lanc = lanczos_top_k(
            op.hvp_flat, dim=H_exact.shape[0], k=10, num_iters=45, seed=0, return_evecs=True
        )
    finally:
        op.close()

    rel_err = torch.linalg.norm(evals_lanc - evals_exact[:10]) / torch.linalg.norm(evals_exact[:10])
    assert rel_err < 1e-6
    # Verify eigenvector residuals ||H v_i - lam_i v_i||
    assert evecs_lanc is not None
    res0 = torch.linalg.norm(H_exact @ evecs_lanc[:, 0] - evals_lanc[0] * evecs_lanc[:, 0])
    assert res0 < 1e-6
