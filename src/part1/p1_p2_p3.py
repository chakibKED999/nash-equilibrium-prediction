"""Solveurs P1, P2 et P3 pour un couple de supports donné (S1, S2)."""

from __future__ import annotations

import time

import numpy as np

from src.manual.cg import (
    conjugate_gradient_least_squares,
    estimate_lipschitz_least_squares,
)
from src.manual.gauss import SingularMatrixError, solve_linear_gauss
from src.manual.simplex_proj import project_simplex
from src.metrics import EPS_PART1_SUCCESS, exploitability, normalize_game
from src.part1.common import (
    SolverResult,
    build_support_system,
    validate_support_solution,
)


def solve_support_p1_gauss(
    A: np.ndarray,
    B: np.ndarray,
    s1: tuple[int, ...] | list[int],
    s2: tuple[int, ...] | list[int],
    normalize_input: bool = True,
    tol: float = 1e-7,
) -> SolverResult:
    """P1 : résolution linéaire exacte par élimination de Gauss manuelle."""
    t0 = time.perf_counter()
    A_use, B_use = normalize_game(A, B) if normalize_input else (np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    M_y, b_y, M_x, b_x = build_support_system(A_use, B_use, s1, s2)
    if M_y.shape[0] != M_y.shape[1] or M_x.shape[0] != M_x.shape[1]:
        return SolverResult("P1", None, None, float("inf"), False, 0, 1, time.perf_counter() - t0)

    try:
        z_y = solve_linear_gauss(M_y, b_y)
        z_x = solve_linear_gauss(M_x, b_x)
    except SingularMatrixError:
        return SolverResult("P1", None, None, float("inf"), False, 1, 1, time.perf_counter() - t0)

    checked = validate_support_solution(A_use, B_use, s1, s2, z_y, z_x, tol=tol)
    elapsed = time.perf_counter() - t0
    if checked is None:
        return SolverResult("P1", None, None, float("inf"), False, 1, 1, elapsed)
    x, y, eps = checked
    return SolverResult("P1", x, y, eps, eps < EPS_PART1_SUCCESS, 1, 1, elapsed)


def _gd_least_squares(
    M: np.ndarray,
    b: np.ndarray,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, int]:
    """Descente de gradient sur ||M z - b||^2 au pas 1/L (L par itération de puissance)."""
    L = estimate_lipschitz_least_squares(M, n_iters=60)
    step = 1.0 / L
    d = M.shape[1]
    z = np.zeros(d, dtype=np.float64)
    if d > 1:
        z[:-1] = 1.0 / float(d - 1)

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        r = M @ z - b
        res_norm = float(np.sqrt(np.dot(r, r)))
        if res_norm <= tol:
            break
        grad = 2.0 * (M.T @ r)
        z = z - step * grad
    return z, iters


def solve_support_p2_gd(
    A: np.ndarray,
    B: np.ndarray,
    s1: tuple[int, ...] | list[int],
    s2: tuple[int, ...] | list[int],
    max_iter: int = 20000,
    tol: float = 1e-8,
    normalize_input: bool = True,
    record_history: bool = False,
) -> SolverResult:
    """P2 : descente de gradient sur ||M z - b||^2 au pas 1/L."""
    t0 = time.perf_counter()
    A_use, B_use = normalize_game(A, B) if normalize_input else (np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    M_y, b_y, M_x, b_x = build_support_system(A_use, B_use, s1, s2)

    history = None
    if not record_history:
        z_y, it_y = _gd_least_squares(M_y, b_y, max_iter=max_iter, tol=tol)
        z_x, it_x = _gd_least_squares(M_x, b_x, max_iter=max_iter, tol=tol)
        iters = max(it_y, it_x)
    else:
        L_y = estimate_lipschitz_least_squares(M_y, n_iters=60)
        L_x = estimate_lipschitz_least_squares(M_x, n_iters=60)
        step_y, step_x = 1.0 / L_y, 1.0 / L_x
        dy, dx = M_y.shape[1], M_x.shape[1]
        z_y = np.zeros(dy, dtype=np.float64)
        z_x = np.zeros(dx, dtype=np.float64)
        if dy > 1:
            z_y[:-1] = 1.0 / float(dy - 1)
        if dx > 1:
            z_x[:-1] = 1.0 / float(dx - 1)

        m, n = A_use.shape
        idx1, idx2 = list(s1), list(s2)
        history = []
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            r_y = M_y @ z_y - b_y
            r_x = M_x @ z_x - b_x
            if it == 1 or it % 20 == 0:
                x_cur = np.zeros(m, dtype=np.float64)
                y_cur = np.zeros(n, dtype=np.float64)
                x_cur[idx1] = project_simplex(z_x[:-1])
                y_cur[idx2] = project_simplex(z_y[:-1])
                history.append(exploitability(A_use, B_use, x_cur, y_cur))
            if float(np.sqrt(np.dot(r_y, r_y))) <= tol and float(np.sqrt(np.dot(r_x, r_x))) <= tol:
                break
            z_y = z_y - step_y * (2.0 * (M_y.T @ r_y))
            z_x = z_x - step_x * (2.0 * (M_x.T @ r_x))

    checked = validate_support_solution(A_use, B_use, s1, s2, z_y, z_x, tol=1e-5)
    elapsed = time.perf_counter() - t0
    if checked is None:
        return SolverResult("P2", None, None, float("inf"), False, iters, 1, elapsed, history)
    x, y, eps = checked
    return SolverResult("P2", x, y, eps, eps < EPS_PART1_SUCCESS, iters, 1, elapsed, history)


def solve_support_p3_cg(
    A: np.ndarray,
    B: np.ndarray,
    s1: tuple[int, ...] | list[int],
    s2: tuple[int, ...] | list[int],
    max_iter: int | None = None,
    tol: float = 1e-11,
    normalize_input: bool = True,
) -> SolverResult:
    """P3 : gradient conjugué (CGLS) sur les moindres carrés ||M z - b||^2."""
    t0 = time.perf_counter()
    A_use, B_use = normalize_game(A, B) if normalize_input else (np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    M_y, b_y, M_x, b_x = build_support_system(A_use, B_use, s1, s2)

    z_y, it_y = conjugate_gradient_least_squares(M_y, b_y, tol=tol, max_iter=max_iter)
    z_x, it_x = conjugate_gradient_least_squares(M_x, b_x, tol=tol, max_iter=max_iter)

    checked = validate_support_solution(A_use, B_use, s1, s2, z_y, z_x, tol=1e-6)
    elapsed = time.perf_counter() - t0
    iters = max(it_y, it_x)
    if checked is None:
        return SolverResult("P3", None, None, float("inf"), False, iters, 1, elapsed)
    x, y, eps = checked
    return SolverResult("P3", x, y, eps, eps < EPS_PART1_SUCCESS, iters, 1, elapsed)
