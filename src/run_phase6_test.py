"""Phase 6 : évaluation unique sur test_in et test_ood des 4 architectures (3 seeds chacune)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.eval import evaluate_checkpoint
from src.train import _append_result_row
from tools.check_frozen import check_frozen

ROOT_DIR = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT_DIR / "results" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"

FINAL_CHECKPOINTS: list[tuple[str, int, str]] = [
    ("mlp", 42, "p4_mlp_expl_seed42.pt"),
    ("mlp", 101, "p5_mlp_seed101.pt"),
    ("mlp", 202, "p5_mlp_seed202.pt"),
    ("gnn", 42, "p4_gnn_expl_seed42.pt"),
    ("gnn", 101, "p5_gnn_seed101.pt"),
    ("gnn", 202, "p5_gnn_seed202.pt"),
    ("axial", 42, "p4_ablation_axial_expl_seed42.pt"),
    ("axial", 101, "p5_axial_seed101.pt"),
    ("axial", 202, "p5_axial_seed202.pt"),
    ("axial_refine", 42, "p4_ablation_refine_expl_seed42.pt"),
    ("axial_refine", 101, "p5_axial_refine_seed101.pt"),
    ("axial_refine", 202, "p5_axial_refine_seed202.pt"),
]


def run_phase6() -> list[dict[str, Any]]:
    """Évalue une seule fois chaque checkpoint final sur test_in et test_ood."""
    if check_frozen() != 0:
        raise RuntimeError("Vérification check_frozen.py échouée : arrêt avant Phase 6.")

    # Vérification préalable que tous les checkpoints existent avant toute évaluation test
    for arch, seed, fname in FINAL_CHECKPOINTS:
        p = CKPT_DIR / fname
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint final manquant : {p} ({arch} seed={seed})")

    outputs: list[dict[str, Any]] = []
    for arch, seed, fname in FINAL_CHECKPOINTS:
        ckpt_path = CKPT_DIR / fname
        out_json = RESULTS_DIR / f"eval_test_{arch}_seed{seed}.json"
        if out_json.exists():
            print(f"[Skip] {out_json.name} déjà produit.")
            outputs.append(json.loads(out_json.read_text(encoding="utf-8")))
            continue

        print(f"[Phase 6] Évaluation test unique : {fname} ({arch}, seed={seed}) ...", flush=True)
        res = evaluate_checkpoint(ckpt_path, ["test_in", "test_ood"], batch_cells=16384)
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        outputs.append(res)

        for sp in ("test_in", "test_ood"):
            ov = res["splits"][sp]["overall"]
            _append_result_row(
                {
                    "exp_id": f"final_{arch}",
                    "phase": "phase6_test",
                    "method": arch,
                    "split": sp,
                    "size": "all",
                    "seed": seed,
                    "n_games": ov["count"],
                    "success_rate": ov["pct_lt_1e-2"],
                    "eps_mean": ov["mean"],
                    "eps_std": ov["std"],
                    "eps_median": ov["median"],
                    "eps_p95": ov["p95"],
                    "pct_lt_1e2": ov["pct_lt_1e-2"],
                    "pct_lt_5e2": ov["pct_lt_5e-2"],
                    "pct_lt_1e6": ov["pct_lt_1e-6"],
                    "iters_mean": "",
                    "iters_median": "",
                    "restarts_mean": 1,
                    "restarts_median": 1,
                    "time_mean_ms": "",
                    "time_median_ms": "",
                    "selection_score": "",
                    "notes": f"ckpt_sha256={res['checkpoint_sha256'][:12]}",
                }
            )
            print(
                f"  -> {sp}: mean={ov['mean']:.5f}, med={ov['median']:.5f}, "
                f"p95={ov['p95']:.5f}, <1e-2={ov['pct_lt_1e-2']:.2f}%, <5e-2={ov['pct_lt_5e-2']:.2f}%",
                flush=True,
            )

    return outputs


if __name__ == "__main__":
    run_phase6()
