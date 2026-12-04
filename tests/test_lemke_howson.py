"""Tests pour Lemke-Howson (classiques, 10 000 jeux aléatoires, théorème de Wilson)."""

import numpy as np

from src.games import CLASSICAL_GAMES, generate_game, sample_family
from src.lemke_howson import solve_lemke_howson, solve_lemke_howson_all_labels
from src.metrics import EPS_LH_LABEL, normalized_exploitability
from src.support_enum import enumerate_equilibria


def test_lemke_howson_classical_games():
    for name, game in CLASSICAL_GAMES.items():
        x, y, info = solve_lemke_howson(game.A, game.B, init_label=1, timeout_sec=5.0)
        assert info["success"], f"{name}: {info}"
        assert info["exploitability"] < EPS_LH_LABEL
        assert x is not None and y is not None

        eqs = solve_lemke_howson_all_labels(game.A, game.B)
        assert len(eqs) >= 1
        for ex, ey in eqs:
            assert normalized_exploitability(game.A, game.B, ex, ey) < EPS_LH_LABEL


def test_lemke_howson_wilson_odd_count_nondegenerate():
    rng = np.random.default_rng(777)
    for _ in range(40):
        m = int(rng.integers(2, 6))
        n = int(rng.integers(2, 6))
        # Jeux continus génériques -> non dégénérés presque sûrement
        A = rng.normal(size=(m, n))
        B = rng.normal(size=(m, n))
        eqs, _ = enumerate_equilibria(A, B, find_all=True, method="p1_gauss")
        assert len(eqs) >= 1
        assert len(eqs) % 2 == 1, f"Théorème de Wilson violé ({m}x{n}): count={len(eqs)}"
        x, y, info = solve_lemke_howson(A, B, init_label=1, timeout_sec=5.0)
        assert info["success"] and info["exploitability"] < EPS_LH_LABEL
        # L'équilibre LH doit appartenir à l'ensemble complet énuméré
        dists = [max(np.max(np.abs(x - ex)), np.max(np.abs(y - ey))) for ex, ey in eqs]
        assert min(dists) < 1e-5


def test_lemke_howson_10000_random_games():
    rng = np.random.default_rng(202612)
    failures = 0
    total = 10000
    for _ in range(total):
        m = int(rng.integers(2, 9))
        n = int(rng.integers(2, 9))
        fam = sample_family(rng)
        A, B, _ = generate_game(m, n, fam, rng)
        x, y, info = solve_lemke_howson(A, B, init_label=1, timeout_sec=5.0)
        if not info["success"] or x is None or y is None or info["exploitability"] >= EPS_LH_LABEL:
            failures += 1

    fail_rate = failures / total
    assert fail_rate < 0.01, f"Taux d'échec trop élevé : {failures}/{total} ({fail_rate:.3%})"
