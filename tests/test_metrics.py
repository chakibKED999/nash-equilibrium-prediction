"""Tests unitaires pour le module gelé src/metrics.py."""

import numpy as np
import pytest
import torch

from src.metrics import (
    aggregate_metrics,
    exploitability,
    exploitability_torch,
    nearest_equilibrium_distance,
    normalize,
    normalize_game,
    normalize_torch,
    normalized_exploitability,
    regrets,
    regrets_torch,
    summarize_exploitability,
)


def test_normalize_constant_and_affine():
    const = np.full((3, 4), 5.0)
    out = normalize(const)
    assert out.shape == (3, 4)
    assert np.all(out == 0.0)

    M = np.array([[1, -1], [-1, 1]], dtype=np.int64)
    nM = normalize(M)
    assert nM.dtype == np.float64
    assert np.allclose(nM, [[1.0, 0.0], [0.0, 1.0]])

    A = np.array([[2.0, -3.0], [5.0, 1.0]])
    A_aff = 7.5 * A + 12.0
    assert np.allclose(normalize(A), normalize(A_aff))


def test_exploitability_and_regrets_matching_pennies():
    A = np.array([[1.0, -1.0], [-1.0, 1.0]])
    B = -A
    x_eq = np.array([0.5, 0.5])
    y_eq = np.array([0.5, 0.5])
    r1, r2 = regrets(A, B, x_eq, y_eq)
    assert abs(r1) < 1e-12
    assert abs(r2) < 1e-12
    assert abs(exploitability(A, B, x_eq, y_eq)) < 1e-12
    assert abs(normalized_exploitability(A, B, x_eq, y_eq)) < 1e-12

    # Stratégie pure exploitable
    x_pure = np.array([1.0, 0.0])
    y_pure = np.array([1.0, 0.0])
    # A*y_pure = [1, -1], J1 joue 1 -> r1 = 0 ; B^T*x_pure = [-1, 1], J2 joue 1 -> r2 = 1 - (-1) = 2
    r1_p, r2_p = regrets(A, B, x_pure, y_pure)
    assert np.isclose(r1_p, 0.0)
    assert np.isclose(r2_p, 2.0)
    assert np.isclose(exploitability(A, B, x_pure, y_pure), 2.0)


def test_torch_matches_numpy_with_and_without_masks():
    rng = np.random.default_rng(42)
    b, m, n = 4, 5, 6
    A_np = rng.uniform(-3.0, 4.0, size=(b, m, n))
    B_np = rng.uniform(-2.0, 5.0, size=(b, m, n))
    x_np = rng.dirichlet(np.ones(m), size=b)
    y_np = rng.dirichlet(np.ones(n), size=b)

    A_t = torch.tensor(A_np, dtype=torch.float64)
    B_t = torch.tensor(B_np, dtype=torch.float64)
    x_t = torch.tensor(x_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)

    eps_t = exploitability_torch(A_t, B_t, x_t, y_t).numpy()
    r1_t, r2_t = regrets_torch(A_t, B_t, x_t, y_t)
    for i in range(b):
        An, Bn = normalize_game(A_np[i], B_np[i])
        An_t = normalize_torch(A_t[i : i + 1])[0].numpy()
        Bn_t = normalize_torch(B_t[i : i + 1])[0].numpy()
        assert np.allclose(An, An_t, atol=1e-12)
        assert np.allclose(Bn, Bn_t, atol=1e-12)
        eps_i = exploitability(A_np[i], B_np[i], x_np[i], y_np[i])
        r1_i, r2_i = regrets(A_np[i], B_np[i], x_np[i], y_np[i])
        assert np.isclose(eps_t[i], eps_i, atol=1e-12)
        assert np.isclose(r1_t[i].item(), r1_i, atol=1e-12)
        assert np.isclose(r2_t[i].item(), r2_i, atol=1e-12)

    # Test avec padding et masques
    A_pad = np.zeros((2, 4, 4), dtype=np.float64)
    B_pad = np.zeros((2, 4, 4), dtype=np.float64)
    x_pad = np.zeros((2, 4), dtype=np.float64)
    y_pad = np.zeros((2, 4), dtype=np.float64)
    row_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    col_mask = torch.tensor([[True, True, True, False], [True, True, False, False]])

    A_sub0 = rng.uniform(-5.0, -1.0, size=(2, 3))
    B_sub0 = rng.uniform(-4.0, -2.0, size=(2, 3))
    x0 = np.array([0.3, 0.7])
    y0 = np.array([0.2, 0.5, 0.3])
    A_pad[0, :2, :3], B_pad[0, :2, :3] = A_sub0, B_sub0
    x_pad[0, :2], y_pad[0, :3] = x0, y0

    A_sub1 = rng.uniform(1.0, 3.0, size=(3, 2))
    B_sub1 = rng.uniform(2.0, 6.0, size=(3, 2))
    x1 = np.array([0.1, 0.4, 0.5])
    y1 = np.array([0.6, 0.4])
    A_pad[1, :3, :2], B_pad[1, :3, :2] = A_sub1, B_sub1
    x_pad[1, :3], y_pad[1, :2] = x1, y1

    An_t = normalize_torch(torch.tensor(A_pad), row_mask, col_mask)
    Bn_t = normalize_torch(torch.tensor(B_pad), row_mask, col_mask)
    eps_masked = exploitability_torch(
        An_t, Bn_t, torch.tensor(x_pad), torch.tensor(y_pad), row_mask, col_mask
    ).numpy()
    assert np.isclose(eps_masked[0], normalized_exploitability(A_sub0, B_sub0, x0, y0), atol=1e-12)
    assert np.isclose(eps_masked[1], normalized_exploitability(A_sub1, B_sub1, x1, y1), atol=1e-12)


def test_aggregates_and_nearest_distance():
    eps = [1e-9, 1e-4, 2e-2, 1e-1]
    sizes = [(2, 2), (2, 2), (3, 3), (3, 3)]
    fams = [0, 1, 0, 1]
    agg = aggregate_metrics(eps, sizes=sizes, families=fams)
    assert agg["overall"]["count"] == 4
    assert np.isclose(agg["overall"]["pct_lt_1e-2"], 50.0)
    assert np.isclose(agg["overall"]["pct_lt_5e-2"], 75.0)
    assert "2x2" in agg["by_size"] and "3x3" in agg["by_size"]
    assert "uniform" in agg["by_family"] and "gaussian" in agg["by_family"]

    eq_x = np.array([[1.0, 0.0], [0.0, 1.0]])
    eq_y = np.array([[1.0, 0.0], [0.0, 1.0]])
    d = nearest_equilibrium_distance(np.array([0.9, 0.1]), np.array([1.0, 0.0]), eq_x, eq_y, 2)
    assert np.isclose(d, np.sqrt(0.02))
    assert summarize_exploitability([])["count"] == 0
