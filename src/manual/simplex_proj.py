"""Projection euclidienne exacte sur le simplexe des probabilités (algorithme par tri)."""

from __future__ import annotations

import numpy as np


_ARANGE_CACHE: dict[int, np.ndarray] = {}


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Projette un vecteur v sur le simplexe {p >= 0, sum(p) = 1}."""
    arr = v if (isinstance(v, np.ndarray) and v.dtype == np.float64) else np.asarray(v, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Attendu un vecteur 1D, reçu shape={arr.shape}")
    d = arr.shape[0]
    if d == 0:
        raise ValueError("Le simplexe vide n'est pas défini.")
    if d == 1:
        return np.ones(1, dtype=np.float64)

    # Décalage par le maximum : invariant sur le simplexe et évite tout dépassement
    shifted = arr - float(arr.max())
    u = np.sort(shifted)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = _ARANGE_CACHE.get(d)
    if ind is None:
        ind = np.arange(1, d + 1, dtype=np.float64)
        _ARANGE_CACHE[d] = ind
    cond = (u - cssv / ind) > 0.0
    rho_idx = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho_idx] / ind[rho_idx])
    p = np.maximum(shifted - theta, 0.0)
    s = float(p.sum())
    if s > 0.0:
        p /= s
    else:
        p.fill(1.0 / d)
    return p
