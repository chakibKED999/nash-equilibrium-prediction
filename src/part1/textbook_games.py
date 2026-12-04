"""Jeux de manuel supplémentaires dont les équilibres sont calculés par P4."""

from __future__ import annotations

import numpy as np

from src.games import KnownGame, register_textbook_computed_games
from src.support_enum import enumerate_equilibria

RAW_TEXTBOOK_GAMES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "inspection_2x2": (
        np.array([[3.0, -1.0], [-5.0, 0.0]], dtype=np.float64),
        np.array([[-10.0, 0.0], [5.0, 0.0]], dtype=np.float64),
    ),
    "penalty_kick_2x2": (
        np.array([[58.0, 95.0], [93.0, 70.0]], dtype=np.float64),
        np.array([[-58.0, -95.0], [-93.0, -70.0]], dtype=np.float64),
    ),
    "hawk_dove_retaliator_3x3": (
        np.array([[-2.0, 2.0, -1.0], [0.0, 1.0, 0.9], [-1.0, 1.1, 1.0]], dtype=np.float64),
        np.array([[-2.0, 0.0, -1.0], [2.0, 1.0, 1.1], [-1.0, 0.9, 1.0]], dtype=np.float64),
    ),
    "asymmetric_3x3_slb": (
        np.array([[3.0, 0.0, 2.0], [0.0, 3.0, 2.0], [2.0, 2.0, 0.0]], dtype=np.float64),
        np.array([[2.0, 3.0, 0.0], [3.0, 2.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64),
    ),
    "jordan_3x3": (
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    ),
    "marketing_3x2": (
        np.array([[4.0, 1.0], [2.0, 3.0], [0.0, 5.0]], dtype=np.float64),
        np.array([[2.0, 3.0], [4.0, 1.0], [5.0, 0.0]], dtype=np.float64),
    ),
    "blotto_3troops_2fields_4x4": (
        np.array(
            [
                [0.0, -1.0, 1.0, 2.0],
                [1.0, 0.0, -1.0, 1.0],
                [-1.0, 1.0, 0.0, -1.0],
                [-2.0, -1.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        -np.array(
            [
                [0.0, -1.0, 1.0, 2.0],
                [1.0, 0.0, -1.0, 1.0],
                [-1.0, 1.0, 0.0, -1.0],
                [-2.0, -1.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
    ),
}


def compute_and_register_textbook_games() -> dict[str, KnownGame]:
    """Calcule les équilibres exacts via P4 et les enregistre dans src.games."""
    computed: dict[str, KnownGame] = {}
    for name, (A, B) in RAW_TEXTBOOK_GAMES.items():
        eqs, _ = enumerate_equilibria(A, B, find_all=True, method="p1_gauss")
        if not eqs:
            raise RuntimeError(f"P4 n'a trouvé aucun équilibre pour le jeu de manuel {name}")
        computed[name] = KnownGame(
            name=name,
            A=A.copy(),
            B=B.copy(),
            equilibria=tuple((x.copy(), y.copy()) for x, y in eqs),
            source="textbook_computed",
        )
    register_textbook_computed_games(computed)
    return computed
