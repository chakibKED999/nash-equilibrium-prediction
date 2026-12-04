"""Métriques de référence gelées pour l'évaluation des équilibres de Nash.

Ce module implémente la normalisation affine dans [0, 1], le calcul des
regrets individuels et de l'exploitabilité (en NumPy et PyTorch), ainsi que
les agrégats statistiques par taille et par famille.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

EPS_NN_SUCCESS = 1e-2
EPS_NN_RELAXED = 5e-2
EPS_PART1_SUCCESS = 1e-6
EPS_LH_LABEL = 1e-8

FAMILY_NAMES: dict[int, str] = {
    0: "uniform",
    1: "gaussian",
    2: "zero_sum",
    3: "common_interest",
    4: "covariant",
    5: "integer_0_3",
    6: "coord_disp_noise",
    7: "classical_aug",
}


def normalize(M: np.ndarray) -> np.ndarray:
    """Normalise une matrice de gains dans [0, 1] par transformation affine positive."""
    arr = np.asarray(M, dtype=np.float64)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def normalize_game(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalise séparément les deux matrices de gains d'un jeu bimatriciel."""
    return normalize(A), normalize(B)


def regrets(
    A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    """Calcule les deux termes de regret (r1, r2) sur les matrices fournies."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u = A_arr @ y_arr
    w = B_arr.T @ x_arr
    r1 = float(u.max() - x_arr @ u)
    r2 = float(w.max() - y_arr @ w)
    return r1, r2


def exploitability(A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Calcule l'exploitabilité totale (somme des regrets) en NumPy."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u = A_arr @ y_arr
    w = B_arr.T @ x_arr
    return float((u.max() - x_arr @ u) + (w.max() - y_arr @ w))


def normalized_regrets(
    A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    """Normalise (A, B) dans [0, 1] puis calcule les deux regrets."""
    An, Bn = normalize_game(A, B)
    return regrets(An, Bn, x, y)


def normalized_exploitability(
    A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray
) -> float:
    """Normalise (A, B) dans [0, 1] puis calcule l'exploitabilité."""
    An, Bn = normalize_game(A, B)
    return exploitability(An, Bn, x, y)


def normalize_torch(
    M: Any,
    row_mask: Any = None,
    col_mask: Any = None,
) -> Any:
    """Normalise un batch de matrices PyTorch (b, m, n) dans [0, 1] avec masques optionnels."""
    import torch

    if row_mask is None and col_mask is None:
        lo = M.amin(dim=(1, 2), keepdim=True)
        hi = M.amax(dim=(1, 2), keepdim=True)
        span = hi - lo
        safe_span = torch.where(span < 1e-12, torch.ones_like(span), span)
        out = (M - lo) / safe_span
        return torch.where(span < 1e-12, torch.zeros_like(out), out)

    b, m, n = M.shape
    valid = torch.ones((b, m, n), dtype=torch.bool, device=M.device)
    if row_mask is not None:
        valid = valid & row_mask.unsqueeze(2)
    if col_mask is not None:
        valid = valid & col_mask.unsqueeze(1)

    inf_pos = torch.finfo(M.dtype).max
    inf_neg = torch.finfo(M.dtype).min
    lo = M.masked_fill(~valid, inf_pos).amin(dim=(1, 2), keepdim=True)
    hi = M.masked_fill(~valid, inf_neg).amax(dim=(1, 2), keepdim=True)
    span = hi - lo
    safe_span = torch.where(span < 1e-12, torch.ones_like(span), span)
    out = ((M - lo) / safe_span).masked_fill(~valid, 0.0)
    return torch.where(span < 1e-12, torch.zeros_like(out), out)


def regrets_torch(
    A: Any,
    B: Any,
    x: Any,
    y: Any,
    row_mask: Any = None,
    col_mask: Any = None,
) -> tuple[Any, Any]:
    """Calcule les regrets batchés (r1, r2) en PyTorch avec masques optionnels."""
    import torch

    u = torch.einsum("bmn,bn->bm", A, y)
    w = torch.einsum("bmn,bm->bn", B, x)
    if row_mask is not None:
        u_best = u.masked_fill(~row_mask, float("-inf")).max(1).values
        u_play = (x * u.masked_fill(~row_mask, 0.0)).sum(1)
    else:
        u_best = u.max(1).values
        u_play = (x * u).sum(1)

    if col_mask is not None:
        w_best = w.masked_fill(~col_mask, float("-inf")).max(1).values
        w_play = (y * w.masked_fill(~col_mask, 0.0)).sum(1)
    else:
        w_best = w.max(1).values
        w_play = (y * w).sum(1)

    return u_best - u_play, w_best - w_play


def exploitability_torch(
    A: Any,
    B: Any,
    x: Any,
    y: Any,
    row_mask: Any = None,
    col_mask: Any = None,
) -> Any:
    """Calcule l'exploitabilité batchée en PyTorch (A,B: (b,m,n), x: (b,m), y: (b,n))."""
    r1, r2 = regrets_torch(A, B, x, y, row_mask=row_mask, col_mask=col_mask)
    return r1 + r2


def nearest_equilibrium_distance(
    x: np.ndarray,
    y: np.ndarray,
    eq_x: np.ndarray,
    eq_y: np.ndarray,
    eq_count: int,
) -> float:
    """Distance L2 minimale entre (x, y) et l'ensemble des équilibres connus."""
    if eq_count <= 0:
        return float("nan")
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    dx = eq_x[:eq_count] - x_arr[None, :]
    dy = eq_y[:eq_count] - y_arr[None, :]
    dists = np.sqrt(np.sum(dx * dx, axis=1) + np.sum(dy * dy, axis=1))
    return float(dists.min())


def summarize_exploitability(
    eps_values: Iterable[float],
    r1_values: Iterable[float] | None = None,
    r2_values: Iterable[float] | None = None,
    dist_values: Iterable[float] | None = None,
) -> dict[str, float]:
    """Calcule les statistiques agrégées (moyenne, médiane, p95, taux sous seuils)."""
    eps = np.asarray(list(eps_values), dtype=np.float64)
    if eps.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
            "pct_lt_1e-2": float("nan"),
            "pct_lt_5e-2": float("nan"),
            "pct_lt_1e-6": float("nan"),
            "pct_lt_1e-8": float("nan"),
        }

    summary: dict[str, float] = {
        "count": int(eps.size),
        "mean": float(np.mean(eps)),
        "std": float(np.std(eps)),
        "median": float(np.median(eps)),
        "p95": float(np.percentile(eps, 95)),
        "max": float(np.max(eps)),
        "pct_lt_1e-2": float(100.0 * np.mean(eps < EPS_NN_SUCCESS)),
        "pct_lt_5e-2": float(100.0 * np.mean(eps < EPS_NN_RELAXED)),
        "pct_lt_1e-6": float(100.0 * np.mean(eps < EPS_PART1_SUCCESS)),
        "pct_lt_1e-8": float(100.0 * np.mean(eps < EPS_LH_LABEL)),
    }
    if r1_values is not None:
        r1 = np.asarray(list(r1_values), dtype=np.float64)
        summary["r1_mean"] = float(np.mean(r1))
        summary["r1_median"] = float(np.median(r1))
    if r2_values is not None:
        r2 = np.asarray(list(r2_values), dtype=np.float64)
        summary["r2_mean"] = float(np.mean(r2))
        summary["r2_median"] = float(np.median(r2))
    if dist_values is not None:
        d = np.asarray(list(dist_values), dtype=np.float64)
        valid_d = d[~np.isnan(d)]
        if valid_d.size > 0:
            summary["nearest_eq_dist_mean"] = float(np.mean(valid_d))
            summary["nearest_eq_dist_median"] = float(np.median(valid_d))
    return summary


def aggregate_metrics(
    eps_values: Iterable[float],
    sizes: Iterable[tuple[int, int]] | None = None,
    families: Iterable[int] | None = None,
    r1_values: Iterable[float] | None = None,
    r2_values: Iterable[float] | None = None,
    dist_values: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Agrège les métriques globalement, par taille (m, n) et par famille."""
    eps = np.asarray(list(eps_values), dtype=np.float64)
    r1 = np.asarray(list(r1_values), dtype=np.float64) if r1_values is not None else None
    r2 = np.asarray(list(r2_values), dtype=np.float64) if r2_values is not None else None
    dist = np.asarray(list(dist_values), dtype=np.float64) if dist_values is not None else None

    result: dict[str, Any] = {
        "overall": summarize_exploitability(eps, r1, r2, dist),
        "by_size": {},
        "by_family": {},
    }

    if sizes is not None:
        sizes_list = [tuple(s) for s in sizes]
        unique_sizes = sorted(set(sizes_list))
        for sz in unique_sizes:
            mask = np.array([s == sz for s in sizes_list], dtype=bool)
            key = f"{sz[0]}x{sz[1]}"
            result["by_size"][key] = summarize_exploitability(
                eps[mask],
                r1[mask] if r1 is not None else None,
                r2[mask] if r2 is not None else None,
                dist[mask] if dist is not None else None,
            )

    if families is not None:
        fam_arr = np.asarray(list(families), dtype=np.int64)
        for fam_id in sorted(set(fam_arr.tolist())):
            mask = fam_arr == fam_id
            fam_name = FAMILY_NAMES.get(int(fam_id), f"family_{fam_id}")
            result["by_family"][fam_name] = summarize_exploitability(
                eps[mask],
                r1[mask] if r1 is not None else None,
                r2[mask] if r2 is not None else None,
                dist[mask] if dist is not None else None,
            )

    return result
