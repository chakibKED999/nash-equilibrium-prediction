"""Tests pour les solveurs P1 à P7, jeux de manuel et Gate G1 sur les jeux classiques."""

import numpy as np

from src.games import CLASSICAL_GAMES
from src.metrics import normalized_exploitability
from src.part1.p1_p2_p3 import (
    solve_support_p1_gauss,
    solve_support_p2_gd,
    solve_support_p3_cg,
)
from src.part1.p4_support_enum import solve_p4_support_enum
from src.part1.p5_p6_p7 import (
    solve_p5_softmax_gd,
    solve_p6_softmax_adam,
    solve_p7_projected_gd,
)
from src.part1.textbook_games import compute_and_register_textbook_games
from src.support_enum import enumerate_equilibria


def test_p1_p2_p3_on_known_supports():
    bos = CLASSICAL_GAMES["battle_of_sexes"]
    for fn in (solve_support_p1_gauss, solve_support_p2_gd, solve_support_p3_cg):
        res = fn(bos.A, bos.B, [0, 1], [0, 1])
        assert res.success, f"{res.method} failed: eps={res.exploitability}"
        assert res.exploitability < 1e-6
        assert np.allclose(res.x, [2.0 / 3.0, 1.0 / 3.0], atol=1e-4)
        assert np.allclose(res.y, [1.0 / 3.0, 2.0 / 3.0], atol=1e-4)

    rps = CLASSICAL_GAMES["rock_paper_scissors"]
    for fn in (solve_support_p1_gauss, solve_support_p2_gd, solve_support_p3_cg):
        res = fn(rps.A, rps.B, [0, 1, 2], [0, 1, 2])
        assert res.success, f"{res.method} failed: eps={res.exploitability}"
        assert res.exploitability < 1e-6


def test_p4_finds_all_classical_equilibria():
    for name, game in CLASSICAL_GAMES.items():
        eqs, _ = enumerate_equilibria(game.A, game.B, find_all=True, method="p1_gauss")
        assert len(eqs) == len(game.equilibria), (
            f"{name}: attendu {len(game.equilibria)} équilibres, trouvé {len(eqs)}"
        )
        for x, y in eqs:
            eps = normalized_exploitability(game.A, game.B, x, y)
            assert eps < 1e-6, f"{name}: eps={eps}"

        for x_ref, y_ref in game.equilibria:
            dists = [
                max(np.max(np.abs(x - x_ref)), np.max(np.abs(y - y_ref)))
                for x, y in eqs
            ]
            assert min(dists) < 1e-6, f"{name}: équilibre {x_ref}, {y_ref} manquant"

        res4 = solve_p4_support_enum(game.A, game.B)
        assert res4.success and res4.exploitability < 1e-6


def test_textbook_computed_games():
    tb = compute_and_register_textbook_games()
    assert len(tb) >= 5
    for name, game in tb.items():
        assert game.source == "textbook_computed"
        assert len(game.equilibria) >= 1
        for x, y in game.equilibria:
            assert normalized_exploitability(game.A, game.B, x, y) < 1e-10, name


def test_p5_p6_p7_on_classical_games():
    # P7 (projection sur le simplexe) atteint < 1e-6 sur tous les jeux classiques, y compris purs.
    # P5 et P6 (paramétrage softmax) plafonnent sur les équilibres purement frontaliers
    # (prisoners_dilemma, saddle_point, chicken) à cause du facteur jacobien x*(1-x) -> 0.
    interior_games = {
        "matching_pennies",
        "battle_of_sexes",
        "rock_paper_scissors",
        "stag_hunt",
        "shapley",
        "pure_coordination",
    }
    for name, game in CLASSICAL_GAMES.items():
        r5 = solve_p5_softmax_gd(game.A, game.B, n_restarts=15, max_iter=5000, seed=42)
        r6 = solve_p6_softmax_adam(game.A, game.B, n_restarts=15, max_iter=4000, seed=42)
        r7 = solve_p7_projected_gd(game.A, game.B, n_restarts=15, max_iter=5000, seed=42)

        assert r7.success and r7.exploitability < 1e-6, f"P7 sur {name}: {r7.exploitability}"
        if name in interior_games:
            assert r5.success and r5.exploitability < 1e-6, f"P5 sur {name}: {r5.exploitability}"
            assert r6.success and r6.exploitability < 1e-6, f"P6 sur {name}: {r6.exploitability}"
        else:
            assert r5.exploitability < 1e-2, f"P5 sur {name}: {r5.exploitability}"
            assert r6.exploitability < 1e-2, f"P6 sur {name}: {r6.exploitability}"
