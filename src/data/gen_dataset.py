"""Génération reproductible des splits train/val_in/val_ood/test_in/test_ood (.npz)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.games import generate_game, sample_family
from src.lemke_howson import solve_lemke_howson
from src.metrics import EPS_LH_LABEL, normalize_game
from src.part1.textbook_games import compute_and_register_textbook_games
from src.support_enum import enumerate_equilibria

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

IN_DIST_SIZES: list[tuple[int, int]] = [
    (m, n) for m in range(2, 9) for n in range(2, 9)
]
VAL_OOD_SIZES: list[tuple[int, int]] = [(9, 9), (10, 10), (7, 10), (10, 7)]
TEST_OOD_SIZES: list[tuple[int, int]] = [
    (11, 11),
    (12, 12),
    (15, 15),
    (20, 20),
    (8, 12),
    (12, 8),
    (5, 15),
    (15, 5),
]

SPLIT_SPECS: dict[str, dict[str, Any]] = {
    "train": {"sizes": IN_DIST_SIZES, "n_games": 4000, "labeled": True, "seed_base": 1000},
    "val_in": {"sizes": IN_DIST_SIZES, "n_games": 300, "labeled": True, "seed_base": 2000},
    "val_ood": {"sizes": VAL_OOD_SIZES, "n_games": 500, "labeled": False, "seed_base": 2900},
    "test_in": {"sizes": IN_DIST_SIZES, "n_games": 300, "labeled": True, "seed_base": 3000},
    "test_ood": {"sizes": TEST_OOD_SIZES, "n_games": 500, "labeled": False, "seed_base": 3900},
}

MAX_EQ_STORE = 16


def game_signature(A: np.ndarray, B: np.ndarray) -> str:
    """Signature SHA-256 du jeu normalisé (arrondi 1e-10) pour détecter toute fuite."""
    An, Bn = normalize_game(A, B)
    h = hashlib.sha256()
    h.update(np.array(An.shape, dtype=np.int32).tobytes())
    h.update(np.round(An, 10).tobytes())
    h.update(np.round(Bn, 10).tobytes())
    return h.hexdigest()


def _raw_game_signature(A: np.ndarray, B: np.ndarray) -> str:
    """Signature SHA-256 des matrices brutes (A, B)."""
    h = hashlib.sha256()
    h.update(np.array(A.shape, dtype=np.int32).tobytes())
    h.update(np.round(A, 10).tobytes())
    h.update(np.round(B, 10).tobytes())
    return h.hexdigest()


def _init_worker_textbook() -> None:
    compute_and_register_textbook_games()


def _generate_size_split_task(args: tuple[str, int, int, int, int, bool]) -> dict[str, Any]:
    """Génère et sauvegarde un fichier data/<split>/m{m}_n{n}.npz."""
    split_name, m, n, target_n, seed, labeled = args
    out_dir = DATA_DIR / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"m{m}_n{n}.npz"

    # Reprise après interruption si fichier déjà complet et valide
    if out_path.exists():
        try:
            with np.load(out_path, allow_pickle=False) as d:
                if d["A"].shape == (target_n, m, n):
                    return {
                        "split": split_name,
                        "size": f"{m}x{n}",
                        "seed": seed,
                        "n_games": target_n,
                        "attempted": int(d["meta_attempted"][0]) if "meta_attempted" in d else target_n,
                        "rejected": int(d["meta_rejected"][0]) if "meta_rejected" in d else 0,
                        "resumed": True,
                        "path": str(out_path.relative_to(ROOT_DIR).as_posix()),
                    }
        except Exception:
            pass

    rng = np.random.default_rng(seed)
    A_list = np.empty((target_n, m, n), dtype=np.float64)
    B_list = np.empty((target_n, m, n), dtype=np.float64)
    fam_list = np.empty(target_n, dtype=np.int64)
    src_list: list[str] = []

    if labeled:
        x_lh_list = np.empty((target_n, m), dtype=np.float64)
        y_lh_list = np.empty((target_n, n), dtype=np.float64)
        enum_all = (m <= 5 and n <= 5)
        if enum_all:
            eq_x_list = np.zeros((target_n, MAX_EQ_STORE, m), dtype=np.float64)
            eq_y_list = np.zeros((target_n, MAX_EQ_STORE, n), dtype=np.float64)
            eq_count_list = np.zeros(target_n, dtype=np.int64)

    attempted = 0
    rejected = 0
    accepted = 0

    while accepted < target_n:
        attempted += 1
        fam = sample_family(rng)
        A, B, meta = generate_game(m, n, fam, rng)

        if labeled:
            x_lh, y_lh, info = solve_lemke_howson(A, B, init_label=1, timeout_sec=5.0)
            if (
                not info["success"]
                or x_lh is None
                or y_lh is None
                or float(info["exploitability"]) >= EPS_LH_LABEL
            ):
                rejected += 1
                continue

            x_lh_list[accepted] = x_lh
            y_lh_list[accepted] = y_lh

            if m <= 5 and n <= 5:
                eqs, _ = enumerate_equilibria(
                    A, B, find_all=True, method="p1_gauss", max_time_sec=0.3
                )
                # S'assurer que l'équilibre LH canonique figure dans eqs si besoin
                if not eqs:
                    eqs = [(x_lh, y_lh)]
                elif not any(
                    np.max(np.abs(ex - x_lh)) <= 1e-5 and np.max(np.abs(ey - y_lh)) <= 1e-5
                    for ex, ey in eqs
                ):
                    eqs.append((x_lh, y_lh))

                cnt = min(len(eqs), MAX_EQ_STORE)
                eq_count_list[accepted] = cnt
                for k_idx in range(cnt):
                    eq_x_list[accepted, k_idx] = eqs[k_idx][0]
                    eq_y_list[accepted, k_idx] = eqs[k_idx][1]

        A_list[accepted] = A
        B_list[accepted] = B
        fam_list[accepted] = fam
        src_list.append(str(meta["source"]))
        accepted += 1

    payload: dict[str, Any] = {
        "A": A_list,
        "B": B_list,
        "family": fam_list,
        "source": np.array(src_list, dtype=np.str_),
        "meta_attempted": np.array([attempted], dtype=np.int64),
        "meta_rejected": np.array([rejected], dtype=np.int64),
    }
    if labeled:
        payload["x_lh"] = x_lh_list
        payload["y_lh"] = y_lh_list
        if m <= 5 and n <= 5:
            payload["eq_x"] = eq_x_list
            payload["eq_y"] = eq_y_list
            payload["eq_count"] = eq_count_list

    tmp_path = out_dir / f"m{m}_n{n}.tmp.npz"
    np.savez_compressed(tmp_path, **payload)
    tmp_path.replace(out_path)

    return {
        "split": split_name,
        "size": f"{m}x{n}",
        "seed": seed,
        "n_games": target_n,
        "attempted": attempted,
        "rejected": rejected,
        "resumed": False,
        "path": str(out_path.relative_to(ROOT_DIR).as_posix()),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _deduplicate_cross_split_leaks(splits: list[str]) -> int:
    """Remplace tout jeu présent dans un split précédent (anti-fuite stricte).

    Priorité : on conserve `train` intact, puis on régénère toute collision
    dans `val_in`, `val_ood`, `test_in`, `test_ood` avec une graine dérivée.
    """
    compute_and_register_textbook_games()
    seen_norm: set[str] = set()
    seen_raw: set[str] = set()
    replaced_total = 0

    for split_name in splits:
        spec = SPLIT_SPECS[split_name]
        labeled = bool(spec["labeled"])
        for idx, (m, n) in enumerate(spec["sizes"]):
            npz_path = DATA_DIR / split_name / f"m{m}_n{n}.npz"
            if not npz_path.exists():
                continue
            with np.load(npz_path, allow_pickle=False) as d:
                data = {k: d[k].copy() for k in d.files}

            A_arr = data["A"]
            B_arr = data["B"]
            n_items = A_arr.shape[0]
            changed = False
            rng = np.random.default_rng(900000 + int(spec["seed_base"]) + 100 * m + n + idx)

            for i in range(n_items):
                sig_n = game_signature(A_arr[i], B_arr[i])
                sig_r = _raw_game_signature(A_arr[i], B_arr[i])
                if split_name != "train" and (sig_n in seen_norm or sig_r in seen_raw):
                    changed = True
                    replaced_total += 1
                    while True:
                        fam = sample_family(rng)
                        A_new, B_new, meta = generate_game(m, n, fam, rng)
                        s_n = game_signature(A_new, B_new)
                        s_r = _raw_game_signature(A_new, B_new)
                        if s_n in seen_norm or s_r in seen_raw:
                            continue
                        if labeled:
                            x_lh, y_lh, info = solve_lemke_howson(A_new, B_new, init_label=1, timeout_sec=5.0)
                            if (
                                not info["success"]
                                or x_lh is None
                                or y_lh is None
                                or float(info["exploitability"]) >= EPS_LH_LABEL
                            ):
                                continue
                            data["x_lh"][i] = x_lh
                            data["y_lh"][i] = y_lh
                            if m <= 5 and n <= 5 and "eq_x" in data:
                                eqs, _ = enumerate_equilibria(
                                    A_new, B_new, find_all=True, method="p1_gauss", max_time_sec=0.3
                                )
                                if not eqs:
                                    eqs = [(x_lh, y_lh)]
                                cnt = min(len(eqs), MAX_EQ_STORE)
                                data["eq_x"][i] = 0.0
                                data["eq_y"][i] = 0.0
                                data["eq_count"][i] = cnt
                                for k_idx in range(cnt):
                                    data["eq_x"][i, k_idx] = eqs[k_idx][0]
                                    data["eq_y"][i, k_idx] = eqs[k_idx][1]
                        A_arr[i] = A_new
                        B_arr[i] = B_new
                        data["family"][i] = fam
                        # Redimensionner tableau de chaînes si nécessaire
                        srcs = data["source"].tolist()
                        srcs[i] = str(meta["source"])
                        data["source"] = np.array(srcs, dtype=np.str_)
                        sig_n, sig_r = s_n, s_r
                        break
                seen_norm.add(sig_n)
                seen_raw.add(sig_r)

            if changed:
                tmp_path = npz_path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp_path, **data)
                tmp_path.replace(npz_path)
    return replaced_total


def generate_all_splits(
    splits: list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Génère les splits demandés en multiprocessing et écrit data/<split>/meta.json."""
    if splits is None:
        splits = ["train", "val_in", "val_ood", "test_in", "test_ood"]
    if workers is None:
        workers = max(1, min(8, os.cpu_count() or 2))

    compute_and_register_textbook_games()
    t0 = time.perf_counter()

    tasks: list[tuple[str, int, int, int, int, bool]] = []
    for split_name in splits:
        spec = SPLIT_SPECS[split_name]
        seed_base = int(spec["seed_base"])
        n_games = int(spec["n_games"])
        labeled = bool(spec["labeled"])
        for idx, (m, n) in enumerate(spec["sizes"]):
            seed = seed_base + idx if "ood" in split_name else seed_base + 100 * m + n
            tasks.append((split_name, m, n, n_games, seed, labeled))

    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker_textbook
        ) as pool:
            for item in pool.map(_generate_size_split_task, tasks):
                results.append(item)
                print(
                    f"[Dataset] {item['split']} {item['size']} : "
                    f"{item['n_games']} jeux (rejetés={item['rejected']}, resumed={item['resumed']})"
                )
    else:
        for t in tasks:
            item = _generate_size_split_task(t)
            results.append(item)
            print(
                f"[Dataset] {item['split']} {item['size']} : "
                f"{item['n_games']} jeux (rejetés={item['rejected']}, resumed={item['resumed']})"
            )

    replaced = _deduplicate_cross_split_leaks(
        ["train", "val_in", "val_ood", "test_in", "test_ood"]
    )
    print(f"[Dataset] Déduplication inter-splits terminée ({replaced} collisions remplacées).")

    # Écriture de meta.json pour chaque split
    meta_by_split: dict[str, Any] = {}
    for split_name in splits:
        split_items = [r for r in results if r["split"] == split_name]
        split_dir = DATA_DIR / split_name
        hashes = {}
        for item in split_items:
            p = ROOT_DIR / item["path"]
            hashes[p.name] = _file_sha256(p)

        total_att = sum(int(i["attempted"]) for i in split_items)
        total_rej = sum(int(i["rejected"]) for i in split_items)
        meta = {
            "split": split_name,
            "seed_base": SPLIT_SPECS[split_name]["seed_base"],
            "n_games_per_size": SPLIT_SPECS[split_name]["n_games"],
            "labeled": SPLIT_SPECS[split_name]["labeled"],
            "numpy_version": np.__version__,
            "total_attempted": total_att,
            "total_rejected": total_rej,
            "rejection_rate": (total_rej / total_att) if total_att > 0 else 0.0,
            "cross_split_replacements": replaced,
            "files": hashes,
            "items": split_items,
        }
        (split_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        meta_by_split[split_name] = meta

    print(f"[Dataset] Génération complète terminée en {time.perf_counter() - t0:.1f}s.")
    return meta_by_split


def main() -> int:
    parser = argparse.ArgumentParser(description="Générateur de dataset Nash.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val_in", "val_ood", "test_in", "test_ood"],
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    generate_all_splits(splits=args.splits, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
