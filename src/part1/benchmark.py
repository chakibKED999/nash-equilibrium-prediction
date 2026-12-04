"""Protocole de comparaison des solveurs de la Partie I (P1 à P7)."""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from src.games import generate_game, sample_family
from src.lemke_howson import solve_lemke_howson
from src.metrics import EPS_PART1_SUCCESS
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

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_CSV = ROOT_DIR / "results" / "results.csv"

SIZES_PART1: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 15, 20)

RESULTS_CSV_HEADER = [
    "exp_id",
    "phase",
    "method",
    "split",
    "size",
    "seed",
    "n_games",
    "success_rate",
    "eps_mean",
    "eps_std",
    "eps_median",
    "eps_p95",
    "pct_lt_1e2",
    "pct_lt_5e2",
    "pct_lt_1e6",
    "iters_mean",
    "iters_median",
    "restarts_mean",
    "restarts_median",
    "time_mean_ms",
    "time_median_ms",
    "selection_score",
    "notes",
]


def _eval_single_game_worker(args: tuple[int, int, int, int, int]) -> dict[str, tuple[float, bool, int, int, float]]:
    """Exécute P1..P7 sur un seul jeu aléatoire (worker parallélisable)."""
    n, game_idx, game_seed, n_restarts, max_iter = args
    rng = np.random.default_rng(game_seed)
    fam = sample_family(rng)
    A, B, _ = generate_game(n, n, fam, rng)

    out: dict[str, tuple[float, bool, int, int, float]] = {}

    # Support de référence obtenu par Lemke-Howson pour P1, P2, P3
    x_lh, y_lh, lh_info = solve_lemke_howson(A, B, init_label=1, timeout_sec=3.0)
    if lh_info["success"] and x_lh is not None and y_lh is not None:
        s1 = tuple(np.nonzero(x_lh > 1e-7)[0].tolist())
        s2 = tuple(np.nonzero(y_lh > 1e-7)[0].tolist())
        if len(s1) >= 1 and len(s2) >= 1:
            for pid, fn in (
                ("P1", solve_support_p1_gauss),
                ("P2", solve_support_p2_gd),
                ("P3", solve_support_p3_cg),
            ):
                res = fn(A, B, s1, s2)
                out[pid] = (
                    float(res.exploitability),
                    bool(res.success),
                    int(res.iterations),
                    int(res.restarts_used),
                    float(res.elapsed_sec),
                )

    if n <= 8:
        res4 = solve_p4_support_enum(A, B, method="p1_gauss", max_time_sec=2.0)
        out["P4"] = (
            float(res4.exploitability),
            bool(res4.success),
            int(res4.iterations),
            int(res4.restarts_used),
            float(res4.elapsed_sec),
        )

    solver_seed = 900000 + n * 1000 + game_idx
    r5 = solve_p5_softmax_gd(A, B, n_restarts=n_restarts, max_iter=max_iter, seed=solver_seed)
    r6 = solve_p6_softmax_adam(A, B, n_restarts=n_restarts, max_iter=max_iter, seed=solver_seed)
    r7 = solve_p7_projected_gd(A, B, n_restarts=n_restarts, max_iter=max_iter, seed=solver_seed)
    for pid, res in (("P5", r5), ("P6", r6), ("P7", r7)):
        out[pid] = (
            float(res.exploitability),
            bool(res.success),
            int(res.iterations),
            int(res.restarts_used),
            float(res.elapsed_sec),
        )
    return out


def _append_rows_to_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_CSV_HEADER)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_part1_benchmark(
    n_games: int = 200,
    sizes: tuple[int, ...] = SIZES_PART1,
    n_restarts: int = 6,
    max_iter: int = 1500,
    base_seed: int = 5000,
    workers: int | None = None,
) -> list[dict[str, object]]:
    """Compare P1..P7 sur 200 jeux aléatoires par taille et sauvegarde courbes + results.csv."""
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))

    t_start = time.perf_counter()
    summary_rows: list[dict[str, object]] = []

    methods = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
    agg_all: dict[str, list[tuple[float, bool, int, int, float]]] = {m: [] for m in methods}

    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for n in sizes:
            tasks = [
                (n, g_idx, base_seed + 1000 * n + g_idx, n_restarts, max_iter)
                for g_idx in range(n_games)
            ]
            if pool is not None:
                per_game = list(pool.map(_eval_single_game_worker, tasks, chunksize=5))
            else:
                per_game = [_eval_single_game_worker(t) for t in tasks]

            for m_id in methods:
                records = [g[m_id] for g in per_game if m_id in g]
                if not records:
                    continue
                agg_all[m_id].extend(records)
                eps_arr = np.array([r[0] for r in records], dtype=np.float64)
                succ_arr = np.array([r[1] for r in records], dtype=bool)
                iter_arr = np.array([r[2] for r in records], dtype=np.float64)
                rest_arr = np.array([r[3] for r in records], dtype=np.float64)
                time_ms_arr = np.array([r[4] * 1000.0 for r in records], dtype=np.float64)

                finite_eps = eps_arr[np.isfinite(eps_arr)]
                eps_mean = float(np.mean(finite_eps)) if finite_eps.size > 0 else float("inf")
                eps_std = float(np.std(finite_eps)) if finite_eps.size > 0 else float("nan")
                eps_med = float(np.median(eps_arr))
                eps_p95 = float(np.quantile(eps_arr, 0.95, method="nearest"))

                row = {
                    "exp_id": f"part1_{m_id}_{n}x{n}",
                    "phase": "phase1",
                    "method": m_id,
                    "split": "random_part1",
                    "size": f"{n}x{n}",
                    "seed": base_seed,
                    "n_games": int(len(records)),
                    "success_rate": float(100.0 * np.mean(succ_arr)),
                    "eps_mean": eps_mean,
                    "eps_std": eps_std,
                    "eps_median": eps_med,
                    "eps_p95": eps_p95,
                    "pct_lt_1e2": float(100.0 * np.mean(eps_arr < 1e-2)),
                    "pct_lt_5e2": float(100.0 * np.mean(eps_arr < 5e-2)),
                    "pct_lt_1e6": float(100.0 * np.mean(eps_arr < EPS_PART1_SUCCESS)),
                    "iters_mean": float(np.mean(iter_arr)),
                    "iters_median": float(np.median(iter_arr)),
                    "restarts_mean": float(np.mean(rest_arr)),
                    "restarts_median": float(np.median(rest_arr)),
                    "time_mean_ms": float(np.mean(time_ms_arr)),
                    "time_median_ms": float(np.median(time_ms_arr)),
                    "selection_score": "",
                    "notes": f"n_restarts={n_restarts},max_iter={max_iter}",
                }
                summary_rows.append(row)

            print(
                f"[Phase 1] Taille {n}x{n} terminée ({n_games} jeux, cumul {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # Lignes globales agrégées par méthode
    for m_id in methods:
        records = agg_all[m_id]
        if not records:
            continue
        eps_arr = np.array([r[0] for r in records], dtype=np.float64)
        succ_arr = np.array([r[1] for r in records], dtype=bool)
        iter_arr = np.array([r[2] for r in records], dtype=np.float64)
        rest_arr = np.array([r[3] for r in records], dtype=np.float64)
        time_ms_arr = np.array([r[4] * 1000.0 for r in records], dtype=np.float64)
        finite_eps = eps_arr[np.isfinite(eps_arr)]
        summary_rows.append(
            {
                "exp_id": f"part1_{m_id}_all",
                "phase": "phase1",
                "method": m_id,
                "split": "random_part1",
                "size": "all",
                "seed": base_seed,
                "n_games": int(len(records)),
                "success_rate": float(100.0 * np.mean(succ_arr)),
                "eps_mean": float(np.mean(finite_eps)) if finite_eps.size > 0 else float("inf"),
                "eps_std": float(np.std(finite_eps)) if finite_eps.size > 0 else float("nan"),
                "eps_median": float(np.median(eps_arr)),
                "eps_p95": float(np.quantile(eps_arr, 0.95, method="nearest")),
                "pct_lt_1e2": float(100.0 * np.mean(eps_arr < 1e-2)),
                "pct_lt_5e2": float(100.0 * np.mean(eps_arr < 5e-2)),
                "pct_lt_1e6": float(100.0 * np.mean(eps_arr < EPS_PART1_SUCCESS)),
                "iters_mean": float(np.mean(iter_arr)),
                "iters_median": float(np.median(iter_arr)),
                "restarts_mean": float(np.mean(rest_arr)),
                "restarts_median": float(np.median(rest_arr)),
                "time_mean_ms": float(np.mean(time_ms_arr)),
                "time_median_ms": float(np.median(time_ms_arr)),
                "selection_score": "",
                "notes": "global_summary",
            }
        )

    _append_rows_to_csv(summary_rows, RESULTS_CSV)

    # Courbes de convergence représentatives pour P2, P5, P6, P7
    rng_conv = np.random.default_rng(7777)
    A_c, B_c, _ = generate_game(6, 6, 0, rng_conv)
    x_lh, y_lh, _ = solve_lemke_howson(A_c, B_c, init_label=1)
    s1 = tuple(np.nonzero(x_lh > 1e-7)[0].tolist()) if x_lh is not None else (0, 1)
    s2 = tuple(np.nonzero(y_lh > 1e-7)[0].tolist()) if y_lh is not None else (0, 1)

    r2_c = solve_support_p2_gd(A_c, B_c, s1, s2, max_iter=3000, record_history=True)
    r5_c = solve_p5_softmax_gd(A_c, B_c, n_restarts=1, max_iter=3000, seed=11, record_history=True)
    r6_c = solve_p6_softmax_adam(A_c, B_c, n_restarts=1, max_iter=3000, seed=11, record_history=True)
    r7_c = solve_p7_projected_gd(A_c, B_c, n_restarts=1, max_iter=3000, seed=11, record_history=True)

    np.savez_compressed(
        ROOT_DIR / "results" / "part1_convergence.npz",
        p2_hist=np.array(r2_c.history_eps or [], dtype=np.float64),
        p5_hist=np.array(r5_c.history_eps or [], dtype=np.float64),
        p6_hist=np.array(r6_c.history_eps or [], dtype=np.float64),
        p7_hist=np.array(r7_c.history_eps or [], dtype=np.float64),
    )

    return summary_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Partie I (P1 à P7).")
    parser.add_argument("--n-games", type=int, default=200)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES_PART1))
    parser.add_argument("--n-restarts", type=int, default=6)
    parser.add_argument("--max-iter", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    rows = run_part1_benchmark(
        n_games=args.n_games,
        sizes=tuple(args.sizes),
        n_restarts=args.n_restarts,
        max_iter=args.max_iter,
        workers=args.workers,
    )
    print(f"Benchmark Partie I terminé ({len(rows)} lignes ajoutées à {RESULTS_CSV}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
