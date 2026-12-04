"""Wrapper Partie I P4 : énumération de supports."""

from __future__ import annotations

import numpy as np

from src.metrics import EPS_PART1_SUCCESS, normalized_exploitability
from src.part1.common import SolverResult
from src.support_enum import enumerate_equilibria


def solve_p4_support_enum(
    A: np.ndarray,
    B: np.ndarray,
    method: str = "p1_gauss",
    max_time_sec: float | None = 2.0,
) -> SolverResult:
    """P4 : trouve un équilibre exact par énumération de supports de même taille."""
    eqs, info = enumerate_equilibria(
        A,
        B,
        find_all=False,
        method=method,
        max_time_sec=max_time_sec,
        allow_unequal_fallback=True,
    )
    if not eqs:
        return SolverResult(
            method="P4",
            x=None,
            y=None,
            exploitability=float("inf"),
            success=False,
            iterations=int(info["supports_tested"]),
            restarts_used=1,
            elapsed_sec=float(info["elapsed_sec"]),
        )
    x, y = eqs[0]
    eps = normalized_exploitability(A, B, x, y)
    return SolverResult(
        method="P4",
        x=x,
        y=y,
        exploitability=eps,
        success=eps < EPS_PART1_SUCCESS,
        iterations=int(info["supports_tested"]),
        restarts_used=1,
        elapsed_sec=float(info["elapsed_sec"]),
    )
