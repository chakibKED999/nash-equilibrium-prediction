"""Énumération exhaustive de supports (Partie I P4 et ensemble complet pour m,n <= 5)."""

from __future__ import annotations

from itertools import combinations
import time

import numpy as np

from src.manual.cg import conjugate_gradient_least_squares
from src.manual.gauss import SingularMatrixError, solve_linear_gauss
from src.metrics import EPS_PART1_SUCCESS, normalize_game
from src.part1.common import build_support_system, validate_support_solution
from src.part1.p1_p2_p3 import solve_support_p2_gd, solve_support_p3_cg


def _is_duplicate(
    x: np.ndarray,
    y: np.ndarray,
    found: list[tuple[np.ndarray, np.ndarray]],
    dedup_tol: float = 1e-5,
) -> bool:
    for fx, fy in found:
        if np.max(np.abs(fx - x)) <= dedup_tol and np.max(np.abs(fy - y)) <= dedup_tol:
            return True
    return False


def enumerate_equilibria(
    A: np.ndarray,
    B: np.ndarray,
    find_all: bool = True,
    method: str = "p1_gauss",
    max_time_sec: float | None = None,
    tol: float = 1e-7,
    allow_unequal_fallback: bool = True,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, float | int | bool]]:
    """Énumère les équilibres par couples de supports (S1, S2).

    Explore d'abord les supports de même taille k = 1..min(m, n), puis les
    tailles différentes si aucun équilibre n'est trouvé (cas dégénérés).
    """
    t0 = time.perf_counter()
    A_n, B_n = normalize_game(A, B)
    m, n = A_n.shape
    k_max = min(m, n)

    equilibria: list[tuple[np.ndarray, np.ndarray]] = []
    supports_tested = 0
    timed_out = False

    def _solve_pair(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray] | None:
        if method == "p1_gauss":
            M_y, b_y, M_x, b_x = build_support_system(A_n, B_n, s1, s2)
            if M_y.shape[0] == M_y.shape[1] and M_x.shape[0] == M_x.shape[1]:
                try:
                    z_y = solve_linear_gauss(M_y, b_y)
                    z_x = solve_linear_gauss(M_x, b_x)
                except SingularMatrixError:
                    return None
            else:
                z_y, _ = conjugate_gradient_least_squares(M_y, b_y, tol=1e-11)
                z_x, _ = conjugate_gradient_least_squares(M_x, b_x, tol=1e-11)
            checked = validate_support_solution(A_n, B_n, s1, s2, z_y, z_x, tol=tol)
            if checked is None:
                return None
            x, y, eps = checked
            return (x, y) if eps < EPS_PART1_SUCCESS else None

        if method == "p3_cg":
            res = solve_support_p3_cg(A_n, B_n, s1, s2, normalize_input=False)
            return (res.x, res.y) if res.success and res.x is not None and res.y is not None else None

        if method == "p2_gd":
            res = solve_support_p2_gd(A_n, B_n, s1, s2, normalize_input=False)
            return (res.x, res.y) if res.success and res.x is not None and res.y is not None else None

        raise ValueError(f"Méthode interne inconnue : {method}")

    # 1) Supports de même taille k = 1 .. min(m, n)
    for k in range(1, k_max + 1):
        for s1 in combinations(range(m), k):
            for s2 in combinations(range(n), k):
                if max_time_sec is not None and (time.perf_counter() - t0) > max_time_sec:
                    timed_out = True
                    break
                supports_tested += 1
                sol = _solve_pair(s1, s2)
                if sol is not None and not _is_duplicate(sol[0], sol[1], equilibria):
                    equilibria.append(sol)
                    if not find_all:
                        return equilibria, {
                            "supports_tested": supports_tested,
                            "elapsed_sec": time.perf_counter() - t0,
                            "timed_out": False,
                            "used_unequal_fallback": False,
                        }
            if timed_out:
                break
        if timed_out:
            break

    # 2) Repli sur supports de tailles différentes si jeu dégénéré / singulier
    used_fallback = False
    if allow_unequal_fallback and not equilibria and not timed_out:
        used_fallback = True
        for k1 in range(1, m + 1):
            for k2 in range(1, n + 1):
                if k1 == k2:
                    continue
                for s1 in combinations(range(m), k1):
                    for s2 in combinations(range(n), k2):
                        if max_time_sec is not None and (time.perf_counter() - t0) > max_time_sec:
                            timed_out = True
                            break
                        supports_tested += 1
                        M_y, b_y, M_x, b_x = build_support_system(A_n, B_n, s1, s2)
                        z_y, _ = conjugate_gradient_least_squares(M_y, b_y, tol=1e-11)
                        z_x, _ = conjugate_gradient_least_squares(M_x, b_x, tol=1e-11)
                        checked = validate_support_solution(A_n, B_n, s1, s2, z_y, z_x, tol=1e-6)
                        if checked is not None:
                            x, y, eps = checked
                            if eps < EPS_PART1_SUCCESS and not _is_duplicate(x, y, equilibria):
                                equilibria.append((x, y))
                                if not find_all:
                                    return equilibria, {
                                        "supports_tested": supports_tested,
                                        "elapsed_sec": time.perf_counter() - t0,
                                        "timed_out": False,
                                        "used_unequal_fallback": True,
                                    }
                    if timed_out:
                        break
                if timed_out:
                    break
            if timed_out:
                break

    return equilibria, {
        "supports_tested": supports_tested,
        "elapsed_sec": time.perf_counter() - t0,
        "timed_out": timed_out,
        "used_unequal_fallback": used_fallback,
    }
