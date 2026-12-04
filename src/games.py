"""Jeux bimatriciels classiques, jeux de manuel et générateurs GAMUT-inspirés."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KnownGame:
    """Représentation d'un jeu connu avec ses équilibres de Nash de référence."""

    name: str
    A: np.ndarray
    B: np.ndarray
    equilibria: tuple[tuple[np.ndarray, np.ndarray], ...]
    source: str = "classical"


def _arr(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float64)


def _vec(vals: list[float]) -> np.ndarray:
    return np.array(vals, dtype=np.float64)


CLASSICAL_GAMES: dict[str, KnownGame] = {
    "matching_pennies": KnownGame(
        name="matching_pennies",
        A=_arr([[1, -1], [-1, 1]]),
        B=_arr([[-1, 1], [1, -1]]),
        equilibria=((_vec([0.5, 0.5]), _vec([0.5, 0.5])),),
        source="classical",
    ),
    "prisoners_dilemma": KnownGame(
        name="prisoners_dilemma",
        A=_arr([[3, 0], [5, 1]]),
        B=_arr([[3, 5], [0, 1]]),
        equilibria=((_vec([0.0, 1.0]), _vec([0.0, 1.0])),),
        source="classical",
    ),
    "battle_of_sexes": KnownGame(
        name="battle_of_sexes",
        A=_arr([[2, 0], [0, 1]]),
        B=_arr([[1, 0], [0, 2]]),
        equilibria=(
            (_vec([1.0, 0.0]), _vec([1.0, 0.0])),
            (_vec([0.0, 1.0]), _vec([0.0, 1.0])),
            (_vec([2.0 / 3.0, 1.0 / 3.0]), _vec([1.0 / 3.0, 2.0 / 3.0])),
        ),
        source="classical",
    ),
    "rock_paper_scissors": KnownGame(
        name="rock_paper_scissors",
        A=_arr([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]),
        B=_arr([[0, 1, -1], [-1, 0, 1], [1, -1, 0]]),
        equilibria=((_vec([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), _vec([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),),
        source="classical",
    ),
    "stag_hunt": KnownGame(
        name="stag_hunt",
        A=_arr([[4, 0], [3, 3]]),
        B=_arr([[4, 3], [0, 3]]),
        equilibria=(
            (_vec([1.0, 0.0]), _vec([1.0, 0.0])),
            (_vec([0.0, 1.0]), _vec([0.0, 1.0])),
            (_vec([0.75, 0.25]), _vec([0.75, 0.25])),
        ),
        source="classical",
    ),
    "chicken": KnownGame(
        name="chicken",
        A=_arr([[0, -1], [1, -10]]),
        B=_arr([[0, 1], [-1, -10]]),
        equilibria=(
            (_vec([1.0, 0.0]), _vec([0.0, 1.0])),
            (_vec([0.0, 1.0]), _vec([1.0, 0.0])),
            (_vec([0.9, 0.1]), _vec([0.9, 0.1])),
        ),
        source="classical",
    ),
    "shapley": KnownGame(
        name="shapley",
        A=_arr([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
        B=_arr([[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
        equilibria=((_vec([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), _vec([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),),
        source="classical",
    ),
    "pure_coordination": KnownGame(
        name="pure_coordination",
        A=_arr([[1, 0], [0, 1]]),
        B=_arr([[1, 0], [0, 1]]),
        equilibria=(
            (_vec([1.0, 0.0]), _vec([1.0, 0.0])),
            (_vec([0.0, 1.0]), _vec([0.0, 1.0])),
            (_vec([0.5, 0.5]), _vec([0.5, 0.5])),
        ),
        source="classical",
    ),
    "saddle_point": KnownGame(
        name="saddle_point",
        A=_arr([[3, 1], [2, 0]]),
        B=_arr([[-3, -1], [-2, 0]]),
        equilibria=((_vec([1.0, 0.0]), _vec([0.0, 1.0])),),
        source="classical",
    ),
}

# Jeux de manuel supplémentaires dont les équilibres sont vérifiés/calculés par P4 en Phase 1
TEXTBOOK_COMPUTED_GAMES: dict[str, KnownGame] = {}


def register_textbook_computed_games(games: dict[str, KnownGame]) -> None:
    """Enregistre des jeux de manuel calculés par P4 (source='textbook_computed')."""
    TEXTBOOK_COMPUTED_GAMES.clear()
    TEXTBOOK_COMPUTED_GAMES.update(games)


def get_all_known_games() -> dict[str, KnownGame]:
    """Retourne tous les jeux connus (classiques + textbook_computed)."""
    out = dict(CLASSICAL_GAMES)
    out.update(TEXTBOOK_COMPUTED_GAMES)
    return out


def augment_game(
    A: np.ndarray,
    B: np.ndarray,
    rng: np.random.Generator,
    equilibria: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]] | None]:
    """Démultiplie un jeu par permutation de lignes/colonnes et transformation affine positive."""
    m, n = A.shape
    row_perm = rng.permutation(m)
    col_perm = rng.permutation(n)

    scale_a = float(rng.uniform(0.5, 5.0))
    shift_a = float(rng.uniform(-3.0, 3.0))
    scale_b = float(rng.uniform(0.5, 5.0))
    shift_b = float(rng.uniform(-3.0, 3.0))

    A_aug = scale_a * A[row_perm][:, col_perm] + shift_a
    B_aug = scale_b * B[row_perm][:, col_perm] + shift_b

    if equilibria is None:
        return A_aug, B_aug, None

    eq_aug: list[tuple[np.ndarray, np.ndarray]] = []
    for x, y in equilibria:
        eq_aug.append((x[row_perm].copy(), y[col_perm].copy()))
    return A_aug, B_aug, eq_aug


def _embed_classical_to_size(
    game: KnownGame, m: int, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Plonge un jeu classique dans (m, n) via des stratégies strictement dominées."""
    m0, n0 = game.A.shape
    if m < m0 or n < n0:
        # Repli sur un jeu de taille (m, n) basé sur coordination ou somme nulle classique
        if m == n and m % 2 == 1:
            idx = np.arange(m)
            diff = (idx[:, None] - idx[None, :]) % m
            half = (m - 1) // 2
            A = np.where(diff == 0, 0.0, np.where(diff <= half, 1.0, -1.0))
            return A, -A
        A = np.eye(m, n, dtype=np.float64)
        return A, A.copy()

    A = np.empty((m, n), dtype=np.float64)
    B = np.empty((m, n), dtype=np.float64)
    lo_a = float(game.A.min())
    lo_b = float(game.B.min())
    A[:m0, :n0] = game.A
    B[:m0, :n0] = game.B
    if m > m0:
        A[m0:, :] = lo_a - rng.uniform(0.5, 2.0, size=(m - m0, n))
        B[m0:, :] = rng.uniform(lo_b - 1.0, lo_b + 1.0, size=(m - m0, n))
    if n > n0:
        A[:m0, n0:] = rng.uniform(lo_a - 1.0, lo_a + 1.0, size=(m0, n - n0))
        B[:, n0:] = lo_b - rng.uniform(0.5, 2.0, size=(m, n - n0))
    return A, B


def generate_game(
    m: int,
    n: int,
    family: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Génère un jeu (A, B) de taille (m, n) appartenant à la famille demandée (0..7)."""
    meta: dict[str, Any] = {"family": int(family), "source": f"family_{family}"}

    if family == 0:
        A = rng.uniform(0.0, 1.0, size=(m, n))
        B = rng.uniform(0.0, 1.0, size=(m, n))
    elif family == 1:
        A = rng.normal(0.0, 1.0, size=(m, n))
        B = rng.normal(0.0, 1.0, size=(m, n))
    elif family == 2:
        A = rng.uniform(-1.0, 1.0, size=(m, n))
        B = -A
    elif family == 3:
        A = rng.uniform(0.0, 1.0, size=(m, n))
        B = A.copy()
    elif family == 4:
        rho = float(rng.choice([-0.5, 0.0, 0.5, 0.9]))
        A = rng.normal(0.0, 1.0, size=(m, n))
        noise = rng.normal(0.0, 1.0, size=(m, n))
        B = rho * A + np.sqrt(1.0 - rho * rho) * noise
        meta["rho"] = rho
    elif family == 5:
        A = rng.integers(0, 4, size=(m, n)).astype(np.float64)
        B = rng.integers(0, 4, size=(m, n)).astype(np.float64)
    elif family == 6:
        mode = int(rng.integers(0, 2))
        k = min(m, n)
        base = np.zeros((m, n), dtype=np.float64)
        for i in range(k):
            base[i, i] = 1.0
        if mode == 0:
            # Coordination avec bruit
            A = base + rng.normal(0.0, 0.15, size=(m, n))
            B = base + rng.normal(0.0, 0.15, size=(m, n))
        else:
            # Dispersion / anti-coordination avec bruit
            A = (1.0 - base) + rng.normal(0.0, 0.15, size=(m, n))
            B = (1.0 - base) + rng.normal(0.0, 0.15, size=(m, n))
    elif family == 7:
        known = list(get_all_known_games().values())
        exact = [g for g in known if g.A.shape == (m, n)]
        if exact:
            picked = exact[int(rng.integers(0, len(exact)))]
            A_base, B_base = picked.A.copy(), picked.B.copy()
            meta["source"] = f"classical:{picked.name}"
        else:
            eligible = [g for g in known if g.A.shape[0] <= m and g.A.shape[1] <= n]
            picked = eligible[int(rng.integers(0, len(eligible)))]
            A_base, B_base = _embed_classical_to_size(picked, m, n, rng)
            meta["source"] = f"classical_embedded:{picked.name}"
        A, B, _ = augment_game(A_base, B_base, rng)
        return A, B, meta
    else:
        raise ValueError(f"Famille inconnue : {family}")

    return A.astype(np.float64), B.astype(np.float64), meta


FAMILY_PROPORTIONS: tuple[float, ...] = (0.30, 0.10, 0.15, 0.10, 0.15, 0.10, 0.05, 0.05)


def sample_family(rng: np.random.Generator) -> int:
    """Tire un identifiant de famille 0..7 selon les proportions du cahier des charges."""
    return int(rng.choice(8, p=FAMILY_PROPORTIONS))
