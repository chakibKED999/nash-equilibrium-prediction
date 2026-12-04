"""Vérification par différences finies des gradients manuels sur 20 jeux aléatoires."""

import numpy as np

from src.part1.common import hinge_loss_and_logit_grads, hinge_loss_and_strategy_grads


def test_hinge_gradients_finite_differences_20_games():
    rng = np.random.default_rng(2026)
    h = 1e-6

    for idx in range(20):
        m = int(rng.integers(2, 9))
        n = int(rng.integers(2, 9))
        A = rng.normal(size=(m, n))
        B = rng.normal(size=(m, n))
        theta = rng.normal(size=m)
        phi = rng.normal(size=n)

        loss, g_th, g_ph, x, y = hinge_loss_and_logit_grads(A, B, theta, phi)

        # Différences finies centrées par rapport à theta
        fd_th = np.zeros(m, dtype=np.float64)
        for i in range(m):
            e = np.zeros(m, dtype=np.float64)
            e[i] = h
            lp, *_ = hinge_loss_and_logit_grads(A, B, theta + e, phi)
            lm, *_ = hinge_loss_and_logit_grads(A, B, theta - e, phi)
            fd_th[i] = (lp - lm) / (2.0 * h)

        # Différences finies centrées par rapport à phi
        fd_ph = np.zeros(n, dtype=np.float64)
        for j in range(n):
            e = np.zeros(n, dtype=np.float64)
            e[j] = h
            lp, *_ = hinge_loss_and_logit_grads(A, B, theta, phi + e)
            lm, *_ = hinge_loss_and_logit_grads(A, B, theta, phi - e)
            fd_ph[j] = (lp - lm) / (2.0 * h)

        rel_th = np.linalg.norm(g_th - fd_th) / max(1e-12, np.linalg.norm(fd_th))
        rel_ph = np.linalg.norm(g_ph - fd_ph) / max(1e-12, np.linalg.norm(fd_ph))
        assert rel_th < 1e-6, f"Jeu {idx} ({m}x{n}): rel_th={rel_th}"
        assert rel_ph < 1e-6, f"Jeu {idx} ({m}x{n}): rel_ph={rel_ph}"

        # Vérification des gradients directs par rapport à (x, y)
        _, g_x, g_y = hinge_loss_and_strategy_grads(A, B, x, y)
        fd_x = np.zeros(m, dtype=np.float64)
        for i in range(m):
            e = np.zeros(m, dtype=np.float64)
            e[i] = h
            lp, *_ = hinge_loss_and_strategy_grads(A, B, x + e, y)
            lm, *_ = hinge_loss_and_strategy_grads(A, B, x - e, y)
            fd_x[i] = (lp - lm) / (2.0 * h)

        fd_y = np.zeros(n, dtype=np.float64)
        for j in range(n):
            e = np.zeros(n, dtype=np.float64)
            e[j] = h
            lp, *_ = hinge_loss_and_strategy_grads(A, B, x, y + e)
            lm, *_ = hinge_loss_and_strategy_grads(A, B, x, y - e)
            fd_y[j] = (lp - lm) / (2.0 * h)

        rel_x = np.linalg.norm(g_x - fd_x) / max(1e-12, np.linalg.norm(fd_x))
        rel_y = np.linalg.norm(g_y - fd_y) / max(1e-12, np.linalg.norm(fd_y))
        assert rel_x < 1e-6, f"Jeu {idx} ({m}x{n}): rel_x={rel_x}"
        assert rel_y < 1e-6, f"Jeu {idx} ({m}x{n}): rel_y={rel_y}"
