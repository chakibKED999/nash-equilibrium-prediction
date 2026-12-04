"""Tests unitaires pour les jeux classiques et les générateurs de familles."""

import numpy as np

from src.games import CLASSICAL_GAMES, augment_game, generate_game, sample_family
from src.metrics import normalized_exploitability


def test_classical_games_equilibria():
    assert len(CLASSICAL_GAMES) == 9
    for name, game in CLASSICAL_GAMES.items():
        assert len(game.equilibria) >= 1, name
        for x, y in game.equilibria:
            assert np.isclose(x.sum(), 1.0, atol=1e-12), name
            assert np.isclose(y.sum(), 1.0, atol=1e-12), name
            assert np.all(x >= -1e-12) and np.all(y >= -1e-12), name
            eps = normalized_exploitability(game.A, game.B, x, y)
            assert eps < 1e-12, f"{name}: eps={eps}"


def test_augment_game_preserves_equilibria():
    rng = np.random.default_rng(123)
    for name, game in CLASSICAL_GAMES.items():
        A_aug, B_aug, eq_aug = augment_game(game.A, game.B, rng, game.equilibria)
        assert eq_aug is not None
        for x, y in eq_aug:
            eps = normalized_exploitability(A_aug, B_aug, x, y)
            assert eps < 1e-12, f"aug {name}: eps={eps}"


def test_all_families_generate_valid_shapes():
    rng = np.random.default_rng(7)
    for fam in range(8):
        for m, n in [(2, 2), (3, 3), (4, 6), (8, 5)]:
            A, B, meta = generate_game(m, n, fam, rng)
            assert A.shape == (m, n)
            assert B.shape == (m, n)
            assert np.all(np.isfinite(A))
            assert np.all(np.isfinite(B))
            assert meta["family"] == fam

    samples = [sample_family(rng) for _ in range(1000)]
    assert set(samples) == set(range(8))
