"""Entraînement GPU/CPU des modèles neuronaux de la Partie II (RTX 2060 compatible)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.data.gen_dataset import DATA_DIR, SPLIT_SPECS
from src.eval import (
    build_model_from_config,
    compute_selection_score,
    evaluate_model_on_split,
    load_eval_buckets,
)
from src.metrics import normalize_game
from src.models.common import compute_nash_loss
from src.part1.benchmark import RESULTS_CSV, RESULTS_CSV_HEADER
from tools.check_frozen import check_frozen

ROOT_DIR = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT_DIR / "results" / "checkpoints"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_buckets(max_per_size: int | None = None) -> dict[tuple[int, int], dict[str, torch.Tensor]]:
    """Charge et normalise le split train par taille (m, n) en mémoire CPU."""
    buckets: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    train_dir = DATA_DIR / "train"
    for m, n in SPLIT_SPECS["train"]["sizes"]:
        npz_path = train_dir / f"m{m}_n{n}.npz"
        with np.load(npz_path, allow_pickle=False) as d:
            A_raw = d["A"]
            B_raw = d["B"]
            x_lh = d["x_lh"]
            y_lh = d["y_lh"]
            has_eq = "eq_x" in d and "eq_y" in d and "eq_count" in d
            eq_x = d["eq_x"] if has_eq else None
            eq_y = d["eq_y"] if has_eq else None
            eq_cnt = d["eq_count"] if has_eq else None

        count = A_raw.shape[0] if max_per_size is None else min(A_raw.shape[0], max_per_size)
        A_norm = np.empty((count, m, n), dtype=np.float32)
        B_norm = np.empty((count, m, n), dtype=np.float32)
        for i in range(count):
            an, bn = normalize_game(A_raw[i], B_raw[i])
            A_norm[i] = an.astype(np.float32)
            B_norm[i] = bn.astype(np.float32)

        item: dict[str, torch.Tensor] = {
            "A": torch.from_numpy(A_norm),
            "B": torch.from_numpy(B_norm),
            "x_lh": torch.from_numpy(x_lh[:count].astype(np.float32)),
            "y_lh": torch.from_numpy(y_lh[:count].astype(np.float32)),
        }
        if has_eq and eq_x is not None and eq_y is not None and eq_cnt is not None:
            item["eq_x"] = torch.from_numpy(eq_x[:count].astype(np.float32))
            item["eq_y"] = torch.from_numpy(eq_y[:count].astype(np.float32))
            item["eq_count"] = torch.from_numpy(eq_cnt[:count].astype(np.int64))
        buckets[(m, n)] = item
    return buckets


def _iter_size_batches(
    buckets: dict[tuple[int, int], dict[str, torch.Tensor]],
    batch_cells: int,
    rng: np.random.Generator,
):
    """Produit des mini-lots mélangés par taille (m, n), à budget batch_cells constant."""
    batches: list[tuple[tuple[int, int], np.ndarray]] = []
    for (m, n), data in buckets.items():
        n_items = data["A"].shape[0]
        bs = max(1, min(512, batch_cells // (m * n)))
        perm = rng.permutation(n_items)
        for start in range(0, n_items, bs):
            batches.append(((m, n), perm[start : start + bs]))
    order = rng.permutation(len(batches))
    for idx in order:
        yield batches[int(idx)]


def _append_result_row(row: dict[str, Any]) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _train_single_attempt(
    config: dict[str, Any],
    buckets: dict[tuple[int, int], dict[str, torch.Tensor]],
    val_in_buckets: dict[tuple[int, int], dict[str, Any]],
    val_ood_buckets: dict[tuple[int, int], dict[str, Any]],
    device: torch.device,
    lr: float,
    batch_cells: int,
) -> tuple[dict[str, Any], Path]:
    set_seed(int(config["seed"]))
    model = build_model_from_config(config).to(device)
    epochs = int(config.get("epochs", 15))
    weight_decay = float(config.get("weight_decay", 1e-4))
    loss_mode = str(config.get("loss_mode", "hybrid"))
    sup_weight = float(config.get("sup_weight", 0.05))
    use_amp = bool(config.get("amp", False)) and device.type == "cuda"
    perm_aug = bool(config.get("perm_aug", False))
    grad_clip = float(config.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.02
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = np.random.default_rng(int(config["seed"]) + 10000)
    best_score = float("inf")
    best_val_in: dict[str, Any] = {}
    best_val_ood: dict[str, Any] = {}
    best_epoch = 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{config['exp_id']}_seed{config['seed']}.pt"

    cur_batch_cells = batch_cells
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_eps = 0.0
        n_batches = 0
        t_ep = time.perf_counter()

        for (m, n), idx_np in _iter_size_batches(buckets, cur_batch_cells, rng):
            data = buckets[(m, n)]
            idx_t = torch.from_numpy(idx_np)
            A_b = data["A"][idx_t]
            B_b = data["B"][idx_t]
            x_lh_b = data["x_lh"][idx_t]
            y_lh_b = data["y_lh"][idx_t]
            eq_x_b = data["eq_x"][idx_t] if "eq_x" in data else None
            eq_y_b = data["eq_y"][idx_t] if "eq_y" in data else None
            eq_cnt_b = data["eq_count"][idx_t] if "eq_count" in data else None

            if perm_aug:
                rp = torch.from_numpy(rng.permutation(m))
                cp = torch.from_numpy(rng.permutation(n))
                A_b = A_b[:, rp][:, :, cp]
                B_b = B_b[:, rp][:, :, cp]
                x_lh_b = x_lh_b[:, rp]
                y_lh_b = y_lh_b[:, cp]
                if eq_x_b is not None and eq_y_b is not None:
                    eq_x_b = eq_x_b[:, :, rp]
                    eq_y_b = eq_y_b[:, :, cp]

            # Découpage dynamique en cas de pic mémoire OOM
            sub_bs = A_b.shape[0]
            sub_start = 0
            while sub_start < A_b.shape[0]:
                sub_end = min(A_b.shape[0], sub_start + sub_bs)
                try:
                    At = A_b[sub_start:sub_end].to(device, non_blocking=True)
                    Bt = B_b[sub_start:sub_end].to(device, non_blocking=True)
                    xlh = x_lh_b[sub_start:sub_end].to(device, non_blocking=True)
                    ylh = y_lh_b[sub_start:sub_end].to(device, non_blocking=True)
                    ex = eq_x_b[sub_start:sub_end].to(device, non_blocking=True) if eq_x_b is not None else None
                    ey = eq_y_b[sub_start:sub_end].to(device, non_blocking=True) if eq_y_b is not None else None
                    ec = eq_cnt_b[sub_start:sub_end].to(device, non_blocking=True) if eq_cnt_b is not None else None

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        px, py = model(At, Bt)
                        loss, info = compute_nash_loss(
                            At,
                            Bt,
                            px.float(),
                            py.float(),
                            x_lh=xlh,
                            y_lh=ylh,
                            eq_x=ex,
                            eq_y=ey,
                            eq_count=ec,
                            loss_mode=loss_mode,
                            sup_weight=sup_weight,
                        )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Perte NaN ou Inf détectée.")

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()

                    ep_loss += info["loss"]
                    ep_eps += info["eps_mean"]
                    n_batches += 1
                    sub_start = sub_end
                except torch.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if sub_bs <= 1:
                        raise
                    sub_bs = max(1, sub_bs // 2)
                    cur_batch_cells = max(m * n, cur_batch_cells // 2)
                    print(f"[OOM] Réduction batch_cells -> {cur_batch_cells}, sub_bs -> {sub_bs}")

        scheduler.step()

        # Évaluation sur val_in et val_ood (en cache RAM pour accélérer)
        eval_in = evaluate_model_on_split(
            model,
            "val_in",
            device=device,
            batch_cells=cur_batch_cells,
            use_amp=use_amp,
            cached_buckets=val_in_buckets,
            compute_eq_dist=False,
            verify_frozen=False,
        )
        eval_ood = evaluate_model_on_split(
            model,
            "val_ood",
            device=device,
            batch_cells=cur_batch_cells,
            use_amp=use_amp,
            cached_buckets=val_ood_buckets,
            compute_eq_dist=False,
            verify_frozen=False,
        )
        s_val = compute_selection_score(eval_in["overall"], eval_ood["overall"])

        in_ov = eval_in["overall"]
        ood_ov = eval_ood["overall"]
        print(
            f"[{config['exp_id']} s={config['seed']}] Ep {epoch:02d}/{epochs} "
            f"({time.perf_counter() - t_ep:.1f}s) | tr_eps={ep_eps / max(1, n_batches):.4f} "
            f"| val_in(mean={in_ov['mean']:.4f}, med={in_ov['median']:.4f}, p95={in_ov['p95']:.4f}) "
            f"| val_ood(mean={ood_ov['mean']:.4f}, med={ood_ov['median']:.4f}, p95={ood_ov['p95']:.4f}) "
            f"| S={s_val:.5f}"
        )

        if s_val < best_score:
            best_score = s_val
            best_val_in = eval_in
            best_val_ood = eval_ood
            best_epoch = epoch
            torch.save(
                {
                    "config": {**config, "lr": lr, "batch_cells": cur_batch_cells},
                    "epoch": epoch,
                    "selection_score": best_score,
                    "val_in": best_val_in,
                    "val_ood": best_val_ood,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    elapsed_total = time.perf_counter() - t_train_start
    result = {
        "exp_id": config["exp_id"],
        "arch": config["arch"],
        "seed": config["seed"],
        "best_epoch": best_epoch,
        "selection_score": best_score,
        "val_in": best_val_in,
        "val_ood": best_val_ood,
        "elapsed_sec": elapsed_total,
        "checkpoint": str(ckpt_path.relative_to(ROOT_DIR).as_posix()),
    }
    return result, ckpt_path


def train_and_validate(config: dict[str, Any]) -> dict[str, Any]:
    """Lance l'entraînement avec gestion des NaN (lr*0.3, 2 essais max) et journalisation."""
    if check_frozen() != 0:
        raise RuntimeError("Vérification check_frozen.py échouée : arrêt immédiat.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    buckets = load_train_buckets(max_per_size=config.get("max_per_size"))
    val_in_buckets = load_eval_buckets("val_in")
    val_ood_buckets = load_eval_buckets("val_ood")

    lr = float(config.get("lr", 5e-4))
    batch_cells = int(config.get("batch_cells", 16384))
    last_err: Exception | None = None

    for attempt in range(3):
        try:
            res, _ = _train_single_attempt(
                config, buckets, val_in_buckets, val_ood_buckets, device, lr=lr, batch_cells=batch_cells
            )
            for sp_name, sp_res in (("val_in", res["val_in"]), ("val_ood", res["val_ood"])):
                ov = sp_res["overall"]
                _append_result_row(
                    {
                        "exp_id": config["exp_id"],
                        "phase": config.get("phase", "phase4"),
                        "method": config["arch"],
                        "split": sp_name,
                        "size": "all",
                        "seed": config["seed"],
                        "n_games": ov["count"],
                        "success_rate": ov["pct_lt_1e-2"],
                        "eps_mean": ov["mean"],
                        "eps_std": ov["std"],
                        "eps_median": ov["median"],
                        "eps_p95": ov["p95"],
                        "pct_lt_1e2": ov["pct_lt_1e-2"],
                        "pct_lt_5e2": ov["pct_lt_5e-2"],
                        "pct_lt_1e6": ov["pct_lt_1e-6"],
                        "iters_mean": res["best_epoch"],
                        "iters_median": res["best_epoch"],
                        "restarts_mean": 1,
                        "restarts_median": 1,
                        "time_mean_ms": 1000.0 * res["elapsed_sec"],
                        "time_median_ms": 1000.0 * res["elapsed_sec"],
                        "selection_score": res["selection_score"],
                        "notes": json.dumps(
                            {
                                "loss_mode": config.get("loss_mode", "hybrid"),
                                "sup_weight": config.get("sup_weight", 0.05),
                                "lr": lr,
                                "d_model": config.get("d_model"),
                                "n_layers": config.get("n_layers"),
                                "n_refine": config.get("n_refine"),
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            return res
        except (FloatingPointError, RuntimeError) as exc:
            last_err = exc
            if "NaN" in str(exc) or isinstance(exc, FloatingPointError):
                if attempt < 2:
                    lr *= 0.3
                    print(f"[Retry {attempt + 1}/2] Divergence détectée -> nouveau lr = {lr:.2e}")
                    continue
            raise

    assert last_err is not None
    raise last_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Entraînement d'un modèle Nash Partie II.")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--arch", required=True, choices=["mlp", "gnn", "axial", "axial_refine"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-cells", type=int, default=16384)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-refine", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--loss-mode", default="hybrid", choices=["hybrid", "exploitability", "supervised"])
    parser.add_argument("--sup-weight", type=float, default=0.05)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--perm-aug", action="store_true")
    parser.add_argument("--phase", default="phase4")
    args = parser.parse_args()

    cfg = vars(args)
    res = train_and_validate(cfg)
    print(f"Terminé : S = {res['selection_score']:.6f}, ckpt = {res['checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
