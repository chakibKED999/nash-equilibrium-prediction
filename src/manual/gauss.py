"""Résolution de systèmes linéaires par élimination de Gauss avec pivot partiel."""

from __future__ import annotations

import numpy as np


class SingularMatrixError(ValueError):
    """Exception levée lorsqu'une matrice est singulière ou quasi singulière."""


def solve_linear_gauss(M: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Résout M x = b par élimination de Gauss avec pivot partiel (NumPy pur)."""
    A = np.array(M, dtype=np.float64, copy=True)
    rhs = np.array(b, dtype=np.float64, copy=True)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"M doit être carrée, reçu {A.shape}")
    n = A.shape[0]
    if rhs.shape != (n,):
        raise ValueError(f"b doit avoir la forme ({n},), reçu {rhs.shape}")
    if n == 0:
        return np.empty(0, dtype=np.float64)

    scale = max(1.0, float(np.max(np.abs(A))))
    piv_tol = tol * scale

    for k in range(n):
        pivot_rel = int(np.argmax(np.abs(A[k:, k])))
        pivot_row = k + pivot_rel
        pivot_val = A[pivot_row, k]
        if abs(pivot_val) <= piv_tol:
            raise SingularMatrixError(
                f"Pivot quasi nul à l'étape {k} (|pivot|={abs(pivot_val):.3e})."
            )

        if pivot_row != k:
            A[[k, pivot_row]] = A[[pivot_row, k]]
            rhs[k], rhs[pivot_row] = rhs[pivot_row], rhs[k]

        if k + 1 < n:
            factors = A[k + 1 :, k] / A[k, k]
            A[k + 1 :, k:] -= factors[:, None] * A[k, k:]
            A[k + 1 :, k] = 0.0
            rhs[k + 1 :] -= factors * rhs[k]

    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        rem = float(np.dot(A[i, i + 1 :], x[i + 1 :])) if i + 1 < n else 0.0
        x[i] = (rhs[i] - rem) / A[i, i]
    return x
