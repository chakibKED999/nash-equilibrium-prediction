"""Solveurs sans support P5, P6 et P7 sur la perte hinge² (section 3.5)."""

from __future__ import annotations

import time

import numpy as np

from src.manual.adam import ManualAdam
from src.manual.simplex_proj import project_simplex
from src.metrics import EPS_PART1_SUCCESS, normalize_game
from src.part1.common import (
    SolverResult,
    hinge_loss_grads_and_eps,
    softmax,
)


def _sample_initial_logits(
    m: int, n: int, restart_idx: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if restart_idx == 0:
        return np.zeros(m, dtype=np.float64), np.zeros(n, dtype=np.float64)
    scale = 1.5 if restart_idx % 2 == 1 else 3.0
    return rng.normal(0.0, scale, size=m), rng.normal(0.0, scale, size=n)


def _sample_initial_simplex(
    m: int, n: int, restart_idx: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if restart_idx == 0:
        return np.full(m, 1.0 / m, dtype=np.float64), np.full(n, 1.0 / n, dtype=np.float64)
    if restart_idx <= min(m, n):
        # Points proches des sommets pour aider sur les équilibres purs
        x = np.full(m, 0.05 / max(m - 1, 1), dtype=np.float64)
        x[(restart_idx - 1) % m] = 0.95 if m > 1 else 1.0
        y = np.full(n, 0.05 / max(n - 1, 1), dtype=np.float64)
        y[(restart_idx - 1) % n] = 0.95 if n > 1 else 1.0
        return x / x.sum(), y / y.sum()
    return rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))


def solve_p5_softmax_gd(
    A: np.ndarray,
    B: np.ndarray,
    n_restarts: int = 12,
    max_iter: int = 4000,
    lr: float = 4.0,
    seed: int = 0,
    tol: float = EPS_PART1_SUCCESS,
    record_history: bool = False,
) -> SolverResult:
    """P5 : paramétrage softmax + perte hinge² + descente de gradient + redémarrages."""
    t0 = time.perf_counter()
    A_n, B_n = normalize_game(A, B)
    m, n = A_n.shape
    rng = np.random.default_rng(seed)

    best_eps = float("inf")
    best_x: np.ndarray | None = None
    best_y: np.ndarray | None = None
    best_hist: list[float] | None = None
    total_iters = 0
    restarts_used = 0

    for r_idx in range(n_restarts):
        restarts_used = r_idx + 1
        theta, phi = _sample_initial_logits(m, n, r_idx, rng)
        hist: list[float] = []

        for it in range(1, max_iter + 1):
            total_iters += 1
            x = softmax(theta)
            y = softmax(phi)
            _, g_x, g_y, eps = hinge_loss_grads_and_eps(A_n, B_n, x, y)
            g_th = x * (g_x - float(np.dot(x, g_x)))
            g_ph = y * (g_y - float(np.dot(y, g_y)))
            if record_history and (it == 1 or it % 20 == 0 or eps < tol):
                hist.append(eps)
            if eps < best_eps:
                best_eps = eps
                best_x = x.copy()
                best_y = y.copy()
                if record_history:
                    best_hist = list(hist)
            if eps < tol:
                return SolverResult(
                    "P5",
                    best_x,
                    best_y,
                    best_eps,
                    True,
                    total_iters,
                    restarts_used,
                    time.perf_counter() - t0,
                    best_hist if record_history else None,
                )
            step = lr / np.sqrt(1.0 + 0.002 * it)
            theta = theta - step * g_th
            phi = phi - step * g_ph

    return SolverResult(
        "P5",
        best_x,
        best_y,
        best_eps,
        best_eps < tol,
        total_iters,
        restarts_used,
        time.perf_counter() - t0,
        best_hist if record_history else None,
    )


def solve_p6_softmax_adam(
    A: np.ndarray,
    B: np.ndarray,
    n_restarts: int = 12,
    max_iter: int = 3000,
    lr: float = 0.20,
    seed: int = 0,
    tol: float = EPS_PART1_SUCCESS,
    record_history: bool = False,
) -> SolverResult:
    """P6 : softmax + perte hinge² + Adam manuel avec décroissance du pas."""
    t0 = time.perf_counter()
    A_n, B_n = normalize_game(A, B)
    m, n = A_n.shape
    rng = np.random.default_rng(seed)

    best_eps = float("inf")
    best_x: np.ndarray | None = None
    best_y: np.ndarray | None = None
    best_hist: list[float] | None = None
    total_iters = 0
    restarts_used = 0

    for r_idx in range(n_restarts):
        restarts_used = r_idx + 1
        theta, phi = _sample_initial_logits(m, n, r_idx, rng)
        adam = ManualAdam([theta.shape, phi.shape], lr=lr)
        hist: list[float] = []

        for it in range(1, max_iter + 1):
            total_iters += 1
            x = softmax(theta)
            y = softmax(phi)
            _, g_x, g_y, eps = hinge_loss_grads_and_eps(A_n, B_n, x, y)
            g_th = x * (g_x - float(np.dot(x, g_x)))
            g_ph = y * (g_y - float(np.dot(y, g_y)))
            if record_history and (it == 1 or it % 20 == 0 or eps < tol):
                hist.append(eps)
            if eps < best_eps:
                best_eps = eps
                best_x = x.copy()
                best_y = y.copy()
                if record_history:
                    best_hist = list(hist)
            if eps < tol:
                return SolverResult(
                    "P6",
                    best_x,
                    best_y,
                    best_eps,
                    True,
                    total_iters,
                    restarts_used,
                    time.perf_counter() - t0,
                    best_hist if record_history else None,
                )
            cos_factor = 0.5 * (1.0 + np.cos(np.pi * (it - 1) / max_iter))
            cur_lr = lr * (0.01 + 0.99 * cos_factor)
            theta, phi = adam.step([theta, phi], [g_th, g_ph], lr=cur_lr)

    return SolverResult(
        "P6",
        best_x,
        best_y,
        best_eps,
        best_eps < tol,
        total_iters,
        restarts_used,
        time.perf_counter() - t0,
        best_hist if record_history else None,
    )


def solve_p7_projected_gd(
    A: np.ndarray,
    B: np.ndarray,
    n_restarts: int = 12,
    max_iter: int = 4000,
    lr: float = 0.5,
    seed: int = 0,
    tol: float = EPS_PART1_SUCCESS,
    record_history: bool = False,
) -> SolverResult:
    """P7 : descente de gradient projetée sur le simplexe (sans softmax)."""
    t0 = time.perf_counter()
    A_n, B_n = normalize_game(A, B)
    m, n = A_n.shape
    rng = np.random.default_rng(seed)

    best_eps = float("inf")
    best_x: np.ndarray | None = None
    best_y: np.ndarray | None = None
    best_hist: list[float] | None = None
    total_iters = 0
    restarts_used = 0

    for r_idx in range(n_restarts):
        restarts_used = r_idx + 1
        x, y = _sample_initial_simplex(m, n, r_idx, rng)
        hist: list[float] = []

        for it in range(1, max_iter + 1):
            total_iters += 1
            _, g_x, g_y, eps = hinge_loss_grads_and_eps(A_n, B_n, x, y)
            if record_history and (it == 1 or it % 20 == 0 or eps < tol):
                hist.append(eps)
            if eps < best_eps:
                best_eps = eps
                best_x = x.copy()
                best_y = y.copy()
                if record_history:
                    best_hist = list(hist)
            if eps < tol:
                return SolverResult(
                    "P7",
                    best_x,
                    best_y,
                    best_eps,
                    True,
                    total_iters,
                    restarts_used,
                    time.perf_counter() - t0,
                    best_hist if record_history else None,
                )
            step = lr / np.sqrt(1.0 + 0.003 * it)
            x = project_simplex(x - step * g_x)
            y = project_simplex(y - step * g_y)

    return SolverResult(
        "P7",
        best_x,
        best_y,
        best_eps,
        best_eps < tol,
        total_iters,
        restarts_used,
        time.perf_counter() - t0,
        best_hist if record_history else None,
    )
