"""Gradient conjugué et estimation de constante de Lipschitz par itération de puissance."""

from __future__ import annotations

import numpy as np


def estimate_lipschitz_least_squares(
    M: np.ndarray,
    n_iters: int = 60,
    seed: int = 0,
) -> float:
    """Estime la constante de Lipschitz L = 2 * lambda_max(M^T M) de ||Mz - b||^2."""
    M_arr = np.asarray(M, dtype=np.float64)
    d = M_arr.shape[1]
    if d == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d)
    norm_v = float(np.sqrt(np.sum(v * v)))
    if norm_v < 1e-15:
        v = np.ones(d, dtype=np.float64)
        norm_v = float(np.sqrt(d))
    v /= norm_v

    lam = 0.0
    for _ in range(n_iters):
        mv = M_arr @ v
        w = M_arr.T @ mv
        norm_w = float(np.sqrt(np.sum(w * w)))
        if norm_w < 1e-18:
            return 1e-12
        lam = float(np.dot(v, w))
        v = w / norm_w

    # Marge de sécurité de 5 % pour garantir un pas <= 1 / L
    return max(2.0 * lam * 1.05, 1e-12)


def conjugate_gradient_spd(
    H: np.ndarray,
    rhs: np.ndarray,
    x0: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int | None = None,
) -> tuple[np.ndarray, int]:
    """Résout H x = rhs pour H symétrique définie positive par gradient conjugué."""
    H_arr = np.asarray(H, dtype=np.float64)
    b_arr = np.asarray(rhs, dtype=np.float64)
    n = b_arr.shape[0]
    x = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    if max_iter is None:
        max_iter = max(2 * n, 20)

    r = b_arr - H_arr @ x
    p = r.copy()
    rs_old = float(np.dot(r, r))
    if np.sqrt(rs_old) <= tol:
        return x, 0

    iters = 0
    for k in range(max_iter):
        iters = k + 1
        Hp = H_arr @ p
        denom = float(np.dot(p, Hp))
        if denom <= 1e-24:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Hp
        rs_new = float(np.dot(r, r))
        if np.sqrt(rs_new) <= tol:
            break
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new
    return x, iters


def conjugate_gradient_least_squares(
    M: np.ndarray,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    tol: float = 1e-11,
    max_iter: int | None = None,
    damping: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Résout min_z ||M z - b||^2 + damping ||z||^2 via CGLS (NumPy pur)."""
    M_arr = np.asarray(M, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    _, n = M_arr.shape
    z = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    if max_iter is None:
        max_iter = max(4 * n, 40)

    r = b_arr - M_arr @ z
    s = M_arr.T @ r - damping * z
    p = s.copy()
    gamma = float(np.dot(s, s))
    if np.sqrt(gamma) <= tol:
        return z, 0

    iters = 0
    for k in range(max_iter):
        iters = k + 1
        q = M_arr @ p
        denom = float(np.dot(q, q)) + damping * float(np.dot(p, p))
        if denom <= 1e-24:
            break
        alpha = gamma / denom
        z = z + alpha * p
        r = r - alpha * q
        s = M_arr.T @ r - damping * z
        gamma_new = float(np.dot(s, s))
        if np.sqrt(gamma_new) <= tol:
            break
        beta = gamma_new / gamma
        p = s + beta * p
        gamma = gamma_new
    return z, iters
