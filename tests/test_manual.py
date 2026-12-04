"""Tests unitaires pour les routines manuelles d'algèbre linéaire et d'optimisation."""

import numpy as np
import pytest

from src.manual.adam import ManualAdam
from src.manual.cg import (
    conjugate_gradient_least_squares,
    conjugate_gradient_spd,
    estimate_lipschitz_least_squares,
)
from src.manual.gauss import SingularMatrixError, solve_linear_gauss
from src.manual.simplex_proj import project_simplex


def test_gauss_matches_numpy_solve():
    rng = np.random.default_rng(101)
    for n in [1, 2, 5, 10]:
        for _ in range(10):
            M = rng.normal(size=(n, n))
            # Garantir un système bien conditionné
            M += np.eye(n) * 0.5
            b = rng.normal(size=n)
            x_manual = solve_linear_gauss(M, b)
            x_ref = np.linalg.solve(M, b)
            assert np.allclose(x_manual, x_ref, atol=1e-10)


def test_gauss_detects_singular():
    M = np.array([[1.0, 2.0], [2.0, 4.0]])
    b = np.array([1.0, 2.0])
    with pytest.raises(SingularMatrixError):
        solve_linear_gauss(M, b)


def test_cg_and_lipschitz():
    rng = np.random.default_rng(202)
    M = rng.normal(size=(7, 5))
    b = rng.normal(size=7)
    L_est = estimate_lipschitz_least_squares(M, n_iters=100)
    svals = np.linalg.svd(M, compute_uv=False)
    L_exact = 2.0 * (svals[0] ** 2)
    assert L_est >= 0.99 * L_exact
    assert L_est <= 1.15 * L_exact

    # CG SPD sur M^T M + 0.1 I
    H = M.T @ M + 0.1 * np.eye(5)
    rhs = M.T @ b
    z_cg, iters = conjugate_gradient_spd(H, rhs, tol=1e-12)
    z_ref = np.linalg.solve(H, rhs)
    assert np.allclose(z_cg, z_ref, atol=1e-9)
    assert iters <= 15

    # CGLS sur système surdéterminé
    z_ls, _ = conjugate_gradient_least_squares(M, b, tol=1e-11)
    z_lstsq, *_ = np.linalg.lstsq(M, b, rcond=None)
    assert np.allclose(z_ls, z_lstsq, atol=1e-8)


def test_simplex_projection_kkt_and_invariance():
    rng = np.random.default_rng(303)
    for d in [1, 2, 5, 20]:
        for scale in [1.0, 1e3]:
            v = rng.normal(size=d) * scale
            p = project_simplex(v)
            assert np.all(p >= -1e-15)
            assert np.isclose(p.sum(), 1.0, atol=1e-12)
            # Optimalité KKT : pour tout i avec p_i > 0, (p_i - v_i) est constant = theta,
            # et pour p_j == 0, -v_j >= -theta (i.e. v_j <= -theta)
            pos = p > 1e-12
            if np.any(pos):
                theta = np.mean(v[pos] - p[pos])
                assert np.allclose(v[pos] - p[pos], theta, atol=1e-9)
                if np.any(~pos):
                    assert np.all(v[~pos] <= theta + 1e-9)


def test_manual_adam_minimizes_quadratic():
    # Minimiser f(x) = 0.5 * sum(w * (x - target)^2)
    target = np.array([1.5, -2.0, 0.7])
    w = np.array([1.0, 3.0, 0.5])
    x = np.zeros(3, dtype=np.float64)
    opt = ManualAdam([x.shape], lr=0.1)
    for _ in range(300):
        grad = w * (x - target)
        [x] = opt.step([x], [grad])
    assert np.allclose(x, target, atol=1e-4)
