"""Orchestrateur résumable pour les expériences Phase 4 (ablations/tuning) et Phase 5 (multi-seeds)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.train import RESULTS_CSV, train_and_validate

ROOT_DIR = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT_DIR / "results" / "checkpoints"


def _already_done(exp_id: str, seed: int) -> bool:
    ckpt = CKPT_DIR / f"{exp_id}_seed{seed}.pt"
    if not ckpt.exists() or not RESULTS_CSV.exists():
        return False
    df = pd.read_csv(RESULTS_CSV)
    sub = df[(df["exp_id"] == exp_id) & (df["seed"] == seed) & (df["split"] == "val_ood")]
    return not sub.empty


def get_phase4_configs(epochs: int = 12) -> list[dict[str, Any]]:
    """Retourne les expériences d'exploration, comparaison et ablation sur val_in/val_ood."""
    return [
        {
            "exp_id": "p4_mlp_hybrid",
            "arch": "mlp",
            "seed": 42,
            "epochs": epochs,
            "lr": 1e-3,
            "batch_cells": 16384,
            "hidden_dim": 512,
            "dropout": 0.05,
            "loss_mode": "hybrid",
            "sup_weight": 0.05,
            "perm_aug": True,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_gnn_hybrid",
            "arch": "gnn",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_layers": 6,
            "dropout": 0.0,
            "loss_mode": "hybrid",
            "sup_weight": 0.05,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_axial_hybrid",
            "arch": "axial",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 6,
            "dropout": 0.0,
            "loss_mode": "hybrid",
            "sup_weight": 0.05,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_axial_refine_hybrid",
            "arch": "axial_refine",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 6,
            "n_refine": 6,
            "dropout": 0.0,
            "loss_mode": "hybrid",
            "sup_weight": 0.05,
            "phase": "phase4",
        },
        # Ablations de la fonction de perte (Point d'attention #1 du PDF)
        {
            "exp_id": "p4_ablation_axial_sup",
            "arch": "axial",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 6,
            "dropout": 0.0,
            "loss_mode": "supervised",
            "sup_weight": 1.0,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_ablation_axial_expl",
            "arch": "axial",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 6,
            "dropout": 0.0,
            "loss_mode": "exploitability",
            "sup_weight": 0.0,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_ablation_refine_expl",
            "arch": "axial_refine",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 6,
            "n_refine": 6,
            "dropout": 0.0,
            "loss_mode": "exploitability",
            "sup_weight": 0.0,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_mlp_expl",
            "arch": "mlp",
            "seed": 42,
            "epochs": epochs,
            "lr": 1e-3,
            "batch_cells": 16384,
            "hidden_dim": 512,
            "dropout": 0.05,
            "loss_mode": "exploitability",
            "sup_weight": 0.0,
            "perm_aug": True,
            "phase": "phase4",
        },
        {
            "exp_id": "p4_gnn_expl",
            "arch": "gnn",
            "seed": 42,
            "epochs": epochs,
            "lr": 5e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_layers": 6,
            "dropout": 0.0,
            "loss_mode": "exploitability",
            "sup_weight": 0.0,
            "phase": "phase4",
        },
        # Tuning de profondeur de raffinement
        {
            "exp_id": "p4_refine_k10",
            "arch": "axial_refine",
            "seed": 42,
            "epochs": 16,
            "lr": 4e-4,
            "batch_cells": 16384,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 6,
            "n_refine": 10,
            "dropout": 0.0,
            "loss_mode": "exploitability",
            "sup_weight": 0.0,
            "phase": "phase4",
        },
    ]


def get_phase5_configs() -> list[dict[str, Any]]:
    """Retourne les runs multi-seeds (101, 202) complétant la seed 42 de Phase 4."""
    base_specs = [
        ("p5_mlp", "mlp", {"lr": 1e-3, "hidden_dim": 512, "dropout": 0.05, "perm_aug": True}),
        ("p5_gnn", "gnn", {"lr": 5e-4, "d_model": 128, "n_layers": 6, "dropout": 0.0}),
        ("p5_axial", "axial", {"lr": 5e-4, "d_model": 128, "n_heads": 4, "n_layers": 6, "dropout": 0.0}),
        (
            "p5_axial_refine",
            "axial_refine",
            {"lr": 5e-4, "d_model": 128, "n_heads": 4, "n_layers": 6, "n_refine": 6, "dropout": 0.0},
        ),
    ]
    configs: list[dict[str, Any]] = []
    for exp_id, arch, extra in base_specs:
        for seed in (101, 202):
            cfg: dict[str, Any] = {
                "exp_id": exp_id,
                "arch": arch,
                "seed": seed,
                "epochs": 12,
                "batch_cells": 16384,
                "loss_mode": "exploitability",
                "sup_weight": 0.0,
                "amp": True,
                "phase": "phase5",
            }
            cfg.update(extra)
            configs.append(cfg)
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Lance les suites Phase 4 ou Phase 5.")
    parser.add_argument("--suite", default="phase4", choices=["phase4", "phase5"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--only", nargs="+", default=None)
    args = parser.parse_args()

    configs = get_phase4_configs(epochs=args.epochs) if args.suite == "phase4" else get_phase5_configs()
    if args.only is not None:
        allow = set(args.only)
        configs = [c for c in configs if c["exp_id"] in allow]

    for cfg in configs:
        if args.amp:
            cfg["amp"] = True
        if _already_done(cfg["exp_id"], int(cfg["seed"])):
            print(f"[Skip] {cfg['exp_id']} seed={cfg['seed']} déjà terminé.", flush=True)
            continue
        print(f"\n=== Démarrage {cfg['exp_id']} (arch={cfg['arch']}, loss={cfg['loss_mode']}) ===", flush=True)
        res = train_and_validate(cfg)
        print(
            f"=== Terminé {cfg['exp_id']} : S={res['selection_score']:.6f} ({res['elapsed_sec']:.1f}s) ===",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
