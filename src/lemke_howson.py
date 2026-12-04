"""Oracle Lemke-Howson pour les jeux bimatriciels (NumPy pur, règle lexicographique)."""

from __future__ import annotations

import time

import numpy as np

from src.metrics import EPS_LH_LABEL, normalize_game, normalized_exploitability


def _lex_leaving_row(
    tableau: np.ndarray,
    enter_col: int,
    inv_cols: slice,
    piv_tol: float = 1e-12,
) -> int | None:
    """Sélectionne la ligne sortante selon le test du rapport lexicographique."""
    col = tableau[:, enter_col]
    candidates = np.nonzero(col > piv_tol)[0]
    if candidates.size == 0:
        return None
    if candidates.size == 1:
        return int(candidates[0])

    rhs_col = tableau.shape[1] - 1
    best_row = int(candidates[0])
    best_vec = np.concatenate(
        ([tableau[best_row, rhs_col]], tableau[best_row, inv_cols])
    ) / col[best_row]

    for r in candidates[1:]:
        r_int = int(r)
        cand_vec = np.concatenate(
            ([tableau[r_int, rhs_col]], tableau[r_int, inv_cols])
        ) / col[r_int]
        diff = cand_vec - best_vec
        # Premier indice significativement non nul
        nz = np.nonzero(np.abs(diff) > 1e-13)[0]
        if nz.size > 0 and diff[nz[0]] < 0.0:
            best_row = r_int
            best_vec = cand_vec
    return best_row


def _pivot_inplace(tableau: np.ndarray, row: int, col: int) -> None:
    piv = tableau[row, col]
    tableau[row, :] /= piv
    factor = tableau[:, col].copy()
    factor[row] = 0.0
    tableau -= factor[:, None] * tableau[row : row + 1, :]
    tableau[row, col] = 1.0


def _run_lemke_howson_once(
    A_pos: np.ndarray,
    B_pos: np.ndarray,
    init_label: int,
    max_pivots: int,
    timeout_sec: float,
) -> tuple[np.ndarray, np.ndarray, int, bool] | None:
    """Exécute un chemin de Lemke-Howson depuis le label initial (1..m+n)."""
    t0 = time.perf_counter()
    m, n = A_pos.shape
    if not (1 <= init_label <= m + n):
        raise ValueError(f"init_label doit être dans [1, {m + n}], reçu {init_label}")

    rhs_col = m + n
    # Tableau 1 : B^T x + I_n s2 = 1_n  (colonnes 0..m-1 = x, m..m+n-1 = s2)
    T1 = np.zeros((n, m + n + 1), dtype=np.float64)
    T1[:, :m] = B_pos.T
    T1[:, m : m + n] = np.eye(n, dtype=np.float64)
    T1[:, rhs_col] = 1.0
    basis1 = list(range(m, m + n))

    # Tableau 2 : I_m s1 + A y = 1_m   (colonnes 0..m-1 = s1, m..m+n-1 = y)
    T2 = np.zeros((m, m + n + 1), dtype=np.float64)
    T2[:, :m] = np.eye(m, dtype=np.float64)
    T2[:, m : m + n] = A_pos
    T2[:, rhs_col] = 1.0
    basis2 = list(range(0, m))

    dropped_col = init_label - 1
    enter_col = dropped_col
    # Au départ, 0..m-1 sont hors-base dans T1, m..m+n-1 sont hors-base dans T2
    in_t1 = enter_col < m
    pivots = 0

    while pivots < max_pivots:
        if (pivots & 63) == 0 and (time.perf_counter() - t0) > timeout_sec:
            return None

        if in_t1:
            row = _lex_leaving_row(T1, enter_col, slice(m, m + n))
            if row is None:
                return None
            _pivot_inplace(T1, row, enter_col)
            leave_col = basis1[row]
            basis1[row] = enter_col
        else:
            row = _lex_leaving_row(T2, enter_col, slice(0, m))
            if row is None:
                return None
            _pivot_inplace(T2, row, enter_col)
            leave_col = basis2[row]
            basis2[row] = enter_col

        pivots += 1
        if leave_col == dropped_col:
            break
        enter_col = leave_col
        in_t1 = not in_t1
    else:
        return None

    x = np.zeros(m, dtype=np.float64)
    for row_idx, col_idx in enumerate(basis1):
        if col_idx < m:
            x[col_idx] = max(0.0, float(T1[row_idx, rhs_col]))

    y = np.zeros(n, dtype=np.float64)
    for row_idx, col_idx in enumerate(basis2):
        if col_idx >= m:
            y[col_idx - m] = max(0.0, float(T2[row_idx, rhs_col]))

    sx = float(np.sum(x))
    sy = float(np.sum(y))
    if sx <= 1e-15 or sy <= 1e-15:
        return None
    x /= sx
    y /= sy
    return x, y, pivots, True


def solve_lemke_howson(
    A: np.ndarray,
    B: np.ndarray,
    init_label: int = 1,
    timeout_sec: float = 5.0,
    max_pivots: int = 100000,
    perturbation_fallback: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, float | int | bool]]:
    """Trouve un équilibre de Nash via Lemke-Howson (label initial par défaut = 1).

    Les matrices sont normalisées dans [0, 1] puis décalées de +1.0 pour être
    strictement positives. En cas d'échec ou d'imprécision sur jeu très
    dégénéré, un repli déterministe avec perturbation ~1e-9 est appliqué.
    """
    t0 = time.perf_counter()
    A_n, B_n = normalize_game(A, B)
    A_pos = A_n + 1.0
    B_pos = B_n + 1.0

    out = _run_lemke_howson_once(A_pos, B_pos, init_label, max_pivots, timeout_sec)
    used_perturbation = False

    if out is not None:
        x, y, pivots, _ = out
        eps = normalized_exploitability(A, B, x, y)
        if eps < EPS_LH_LABEL:
            return x, y, {
                "success": True,
                "exploitability": eps,
                "pivots": pivots,
                "elapsed_sec": time.perf_counter() - t0,
                "used_perturbation": False,
            }

    if perturbation_fallback:
        used_perturbation = True
        m, n = A_n.shape
        # Perturbation déterministe de l'ordre de 1e-9 (symétrie brisée)
        rng = np.random.default_rng(1337 + 31 * m + 17 * n + init_label)
        A_pert = A_pos + rng.uniform(0.0, 1e-9, size=(m, n))
        B_pert = B_pos + rng.uniform(0.0, 1e-9, size=(m, n))
        rem = max(0.2, timeout_sec - (time.perf_counter() - t0))
        out_p = _run_lemke_howson_once(A_pert, B_pert, init_label, max_pivots, rem)
        if out_p is not None:
            x, y, pivots, _ = out_p
            eps = normalized_exploitability(A, B, x, y)
            if eps < EPS_LH_LABEL:
                return x, y, {
                    "success": True,
                    "exploitability": eps,
                    "pivots": pivots,
                    "elapsed_sec": time.perf_counter() - t0,
                    "used_perturbation": True,
                }
            return x, y, {
                "success": False,
                "exploitability": eps,
                "pivots": pivots,
                "elapsed_sec": time.perf_counter() - t0,
                "used_perturbation": True,
            }

    return None, None, {
        "success": False,
        "exploitability": float("inf"),
        "pivots": 0,
        "elapsed_sec": time.perf_counter() - t0,
        "used_perturbation": used_perturbation,
    }


def solve_lemke_howson_all_labels(
    A: np.ndarray,
    B: np.ndarray,
    timeout_per_label_sec: float = 1.0,
    dedup_tol: float = 1e-5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lance Lemke-Howson depuis tous les labels 1..m+n et déduplique les équilibres."""
    m, n = A.shape
    found: list[tuple[np.ndarray, np.ndarray]] = []
    for label in range(1, m + n + 1):
        x, y, info = solve_lemke_howson(A, B, init_label=label, timeout_sec=timeout_per_label_sec)
        if info["success"] and x is not None and y is not None:
            if not any(
                np.max(np.abs(fx - x)) <= dedup_tol and np.max(np.abs(fy - y)) <= dedup_tol
                for fx, fy in found
            ):
                found.append((x, y))
    return found
