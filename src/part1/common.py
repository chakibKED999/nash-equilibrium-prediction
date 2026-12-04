"""Fonctions communes de la Partie I : systèmes de support, perte hinge² et gradients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.metrics import exploitability


@dataclass
class SolverResult:
    """Résultat standardisé d'un solveur de la Partie I."""

    method: str
    x: np.ndarray | None
    y: np.ndarray | None
    exploitability: float
    success: bool
    iterations: int
    restarts_used: int
    elapsed_sec: float
    history_eps: list[float] | None = None


def softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax numériquement stable sur un vecteur 1D."""
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - float(np.max(z))
    exp_z = np.exp(z_shift)
    return exp_z / float(np.sum(exp_z))


def build_support_system(
    A: np.ndarray,
    B: np.ndarray,
    s1: tuple[int, ...] | list[int],
    s2: tuple[int, ...] | list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construit les deux systèmes linéaires (M_y, b_y) et (M_x, b_x) de la section 3.4."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    idx1 = list(s1)
    idx2 = list(s2)
    k1 = len(idx1)
    k2 = len(idx2)

    sub_a = A_arr[np.ix_(idx1, idx2)]
    sub_b = B_arr[np.ix_(idx1, idx2)]

    # Système pour (y_S2, v1) : k1 équations d'indifférence + 1 contrainte de somme
    M_y = np.zeros((k1 + 1, k2 + 1), dtype=np.float64)
    M_y[:k1, :k2] = sub_a
    M_y[:k1, k2] = -1.0
    M_y[k1, :k2] = 1.0
    b_y = np.zeros(k1 + 1, dtype=np.float64)
    b_y[k1] = 1.0

    # Système pour (x_S1, v2) : k2 équations d'indifférence + 1 contrainte de somme
    M_x = np.zeros((k2 + 1, k1 + 1), dtype=np.float64)
    M_x[:k2, :k1] = sub_b.T
    M_x[:k2, k1] = -1.0
    M_x[k2, :k1] = 1.0
    b_x = np.zeros(k2 + 1, dtype=np.float64)
    b_x[k2] = 1.0

    return M_y, b_y, M_x, b_x


def validate_support_solution(
    A: np.ndarray,
    B: np.ndarray,
    s1: tuple[int, ...] | list[int],
    s2: tuple[int, ...] | list[int],
    z_y: np.ndarray,
    z_x: np.ndarray,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Reconstruit (x, y) depuis (z_y, z_x) et vérifie positivité et non-déviation."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    m, n = A_arr.shape
    idx1 = list(s1)
    idx2 = list(s2)
    k1 = len(idx1)
    k2 = len(idx2)

    y_sub = np.asarray(z_y[:k2], dtype=np.float64)
    v1 = float(z_y[k2])
    x_sub = np.asarray(z_x[:k1], dtype=np.float64)
    v2 = float(z_x[k1])

    if not (np.all(np.isfinite(y_sub)) and np.all(np.isfinite(x_sub))):
        return None
    if not (np.isfinite(v1) and np.isfinite(v2)):
        return None

    if np.any(x_sub < -tol) or np.any(y_sub < -tol):
        return None
    if abs(float(np.sum(x_sub)) - 1.0) > tol or abs(float(np.sum(y_sub)) - 1.0) > tol:
        return None

    x = np.zeros(m, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    x[idx1] = np.maximum(x_sub, 0.0)
    y[idx2] = np.maximum(y_sub, 0.0)
    sx = float(np.sum(x))
    sy = float(np.sum(y))
    if sx <= 0.0 or sy <= 0.0:
        return None
    x /= sx
    y /= sy

    u = A_arr @ y
    w = B_arr.T @ x
    if np.any(u > v1 + tol) or np.any(w > v2 + tol):
        return None

    # Vérifier que l'indifférence sur les supports est bien respectée
    if np.any(np.abs(u[idx1] - v1) > tol) or np.any(np.abs(w[idx2] - v2) > tol):
        return None

    eps = exploitability(A_arr, B_arr, x, y)
    if eps > 10.0 * tol and eps > 1e-6:
        return None
    return x, y, eps


def hinge_loss_grads_and_eps(
    A: np.ndarray,
    B: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Calcule L, (g_x, g_y) et l'exploitabilité exacte en une seule passe."""
    u = A @ y
    w = B.T @ x
    v1 = float(np.dot(x, u))
    v2 = float(np.dot(y, w))

    r = np.maximum(0.0, u - v1)
    s = np.maximum(0.0, w - v2)

    eps = float(np.max(r) + np.max(s))
    loss = float(np.dot(r, r) + np.dot(s, s))
    sum_r = float(np.sum(r))
    sum_s = float(np.sum(s))

    By = B @ y
    ATx = A.T @ x

    g_x = -2.0 * sum_r * u + 2.0 * (B @ s - sum_s * By)
    g_y = 2.0 * (A.T @ r - sum_r * ATx) - 2.0 * sum_s * w
    return loss, g_x, g_y, eps


def hinge_loss_and_strategy_grads(
    A: np.ndarray,
    B: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Calcule L(x, y) = ||r||^2 + ||s||^2 et les gradients exacts (g_x, g_y)."""
    loss, g_x, g_y, _ = hinge_loss_grads_and_eps(A, B, x, y)
    return loss, g_x, g_y


def hinge_loss_and_logit_grads(
    A: np.ndarray,
    B: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcule L et les gradients exacts par rapport aux logits (theta, phi)."""
    x = softmax(theta)
    y = softmax(phi)
    loss, g_x, g_y, _ = hinge_loss_grads_and_eps(A, B, x, y)
    grad_theta = x * (g_x - float(np.dot(x, g_x)))
    grad_phi = y * (g_y - float(np.dot(y, g_y)))
    return loss, grad_theta, grad_phi, x, y
