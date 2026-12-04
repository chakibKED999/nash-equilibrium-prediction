"""Optimiseur Adam écrit à la main en NumPy pur."""

from __future__ import annotations

import numpy as np


class ManualAdam:
    """Implémentation manuelle d'Adam sur une liste de tableaux NumPy."""

    def __init__(
        self,
        shapes: list[tuple[int, ...]],
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = [np.zeros(s, dtype=np.float64) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in shapes]

    def step(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
        lr: float | None = None,
    ) -> list[np.ndarray]:
        """Effectue une mise à jour Adam et retourne les nouveaux paramètres."""
        self.t += 1
        step_lr = self.lr if lr is None else float(lr)
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        updated: list[np.ndarray] = []
        one_minus_b1 = 1.0 - self.beta1
        one_minus_b2 = 1.0 - self.beta2
        inv_bc1 = 1.0 / bc1
        inv_bc2 = 1.0 / bc2
        for idx, (p, g) in enumerate(zip(params, grads)):
            m_i = self.m[idx]
            v_i = self.v[idx]
            m_i *= self.beta1
            m_i += one_minus_b1 * g
            v_i *= self.beta2
            v_i += one_minus_b2 * (g * g)
            m_hat = m_i * inv_bc1
            v_hat = v_i * inv_bc2
            updated.append(p - step_lr * m_hat / (np.sqrt(v_hat) + self.eps))
        return updated
