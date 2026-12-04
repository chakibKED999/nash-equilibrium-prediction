"""Vérification Gate G2 du dataset généré (certificats, histogrammes, non-fuite, gel)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.gen_dataset import DATA_DIR, SPLIT_SPECS, game_signature
from src.metrics import EPS_LH_LABEL, FAMILY_NAMES, normalized_exploitability
from tools.check_frozen import register_paths

ROOT_DIR = Path(__file__).resolve().parents[2]


def run_gate_g2(freeze_test: bool = True) -> dict[str, Any]:
    """Vérifie tous les critères Gate G2 et retourne les statistiques pour le rapport."""
    stats: dict[str, Any] = {
        "splits": {},
        "histograms": {
            "sizes": {},
            "families": {},
            "support_sizes_p1": {},
            "support_sizes_p2": {},
            "pure_eq_count": 0,
            "labeled_total": 0,
            "eq_count_dist_le5": {},
        },
        "leakage_collisions": 0,
        "max_label_eps": 0.0,
        "label_failures": 0,
    }

    seen_sigs: dict[str, str] = {}
    test_files_to_freeze: list[str] = []

    for split_name in ["train", "val_in", "val_ood", "test_in", "test_ood"]:
        spec = SPLIT_SPECS[split_name]
        split_dir = DATA_DIR / split_name
        meta_path = split_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        split_count = 0
        for m, n in spec["sizes"]:
            npz_path = split_dir / f"m{m}_n{n}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Fichier manquant pour Gate G2 : {npz_path}")

            if split_name in {"test_in", "test_ood"}:
                test_files_to_freeze.append(str(npz_path.relative_to(ROOT_DIR).as_posix()))

            with np.load(npz_path, allow_pickle=False) as d:
                A_arr = d["A"]
                B_arr = d["B"]
                fam_arr = d["family"]
                n_items = A_arr.shape[0]
                split_count += n_items

                sz_key = f"{m}x{n}"
                stats["histograms"]["sizes"][sz_key] = (
                    stats["histograms"]["sizes"].get(sz_key, 0) + n_items
                )

                for fam_id in fam_arr.tolist():
                    fn = FAMILY_NAMES.get(int(fam_id), f"family_{fam_id}")
                    stats["histograms"]["families"][fn] = (
                        stats["histograms"]["families"].get(fn, 0) + 1
                    )

                # Vérification d'absence de fuite inter-splits
                for i in range(n_items):
                    sig = game_signature(A_arr[i], B_arr[i])
                    prev = seen_sigs.get(sig)
                    if prev is not None and prev != split_name:
                        stats["leakage_collisions"] += 1
                    elif prev is None:
                        seen_sigs[sig] = split_name

                if spec["labeled"]:
                    x_arr = d["x_lh"]
                    y_arr = d["y_lh"]
                    for i in range(n_items):
                        eps = normalized_exploitability(A_arr[i], B_arr[i], x_arr[i], y_arr[i])
                        stats["max_label_eps"] = max(stats["max_label_eps"], eps)
                        if eps >= EPS_LH_LABEL:
                            stats["label_failures"] += 1
                        s1 = int(np.sum(x_arr[i] > 1e-6))
                        s2 = int(np.sum(y_arr[i] > 1e-6))
                        stats["histograms"]["support_sizes_p1"][s1] = (
                            stats["histograms"]["support_sizes_p1"].get(s1, 0) + 1
                        )
                        stats["histograms"]["support_sizes_p2"][s2] = (
                            stats["histograms"]["support_sizes_p2"].get(s2, 0) + 1
                        )
                        if s1 == 1 and s2 == 1:
                            stats["histograms"]["pure_eq_count"] += 1
                        stats["histograms"]["labeled_total"] += 1

                    if m <= 5 and n <= 5 and "eq_count" in d:
                        for cnt in d["eq_count"].tolist():
                            c_int = int(cnt)
                            stats["histograms"]["eq_count_dist_le5"][c_int] = (
                                stats["histograms"]["eq_count_dist_le5"].get(c_int, 0) + 1
                            )

        stats["splits"][split_name] = {
            "count": split_count,
            "rejection_rate": meta.get("rejection_rate", 0.0),
            "total_rejected": meta.get("total_rejected", 0),
            "total_attempted": meta.get("total_attempted", split_count),
        }
        if meta.get("rejection_rate", 0.0) >= 0.01:
            raise AssertionError(
                f"Taux de rejet >= 1% pour {split_name}: {meta.get('rejection_rate')}"
            )

    if stats["label_failures"] > 0:
        raise AssertionError(f"{stats['label_failures']} labels avec eps >= {EPS_LH_LABEL}")
    if stats["leakage_collisions"] > 0:
        raise AssertionError(f"{stats['leakage_collisions']} collisions détectées entre splits !")

    if stats["histograms"]["labeled_total"] > 0:
        stats["histograms"]["pure_eq_pct"] = (
            100.0 * stats["histograms"]["pure_eq_count"] / stats["histograms"]["labeled_total"]
        )

    if freeze_test and test_files_to_freeze:
        rc = register_paths(test_files_to_freeze)
        if rc != 0:
            raise RuntimeError("Échec lors du gel des fichiers de test dans FROZEN.sha256.")

    out_json = ROOT_DIR / "results" / "dataset_stats.json"
    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


if __name__ == "__main__":
    s = run_gate_g2(freeze_test=True)
    print(json.dumps(s, indent=2, ensure_ascii=False))
