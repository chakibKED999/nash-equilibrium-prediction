"""Évaluation des modèles sur val_in/val_ood et exécution unique sur test_in/test_ood."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.gen_dataset import DATA_DIR, SPLIT_SPECS
from src.metrics import (
    aggregate_metrics,
    exploitability,
    nearest_equilibrium_distance,
    normalize_game,
    regrets,
)
from src.models.axial import AxialNashTransformer
from src.models.axial_refine import AxialRefineNash
from src.models.gnn import BipartiteGNNNash
from src.models.mlp import MLPNashBaseline
from tools.check_frozen import check_frozen

ROOT_DIR = Path(__file__).resolve().parents[1]
TEST_RUNS_LOG = ROOT_DIR / "results" / "test_runs.log"


def build_model_from_config(config: dict[str, Any]) -> torch.nn.Module:
    """Instancie l'architecture demandée à partir de sa configuration."""
    arch = config["arch"]
    if arch == "mlp":
        return MLPNashBaseline(
            max_size=int(config.get("max_size", 24)),
            hidden_dim=int(config.get("hidden_dim", 512)),
            dropout=float(config.get("dropout", 0.05)),
        )
    if arch == "gnn":
        return BipartiteGNNNash(
            d_model=int(config.get("d_model", 128)),
            n_layers=int(config.get("n_layers", 6)),
            dropout=float(config.get("dropout", 0.0)),
        )
    if arch == "axial":
        return AxialNashTransformer(
            d_model=int(config.get("d_model", 128)),
            n_heads=int(config.get("n_heads", 4)),
            n_layers=int(config.get("n_layers", 6)),
            dropout=float(config.get("dropout", 0.0)),
        )
    if arch == "axial_refine":
        return AxialRefineNash(
            d_model=int(config.get("d_model", 128)),
            n_heads=int(config.get("n_heads", 4)),
            n_layers=int(config.get("n_layers", 6)),
            n_refine=int(config.get("n_refine", 6)),
            dropout=float(config.get("dropout", 0.0)),
        )
    raise ValueError(f"Architecture inconnue : {arch}")


def compute_selection_score(val_in_overall: dict[str, float], val_ood_overall: dict[str, float]) -> float:
    """Score de sélection S (section 8.5) : 35% val_in + 65% val_ood sur mean/median/p95."""
    s_in = (
        0.4 * float(val_in_overall["mean"])
        + 0.3 * float(val_in_overall["median"])
        + 0.3 * float(val_in_overall["p95"])
    )
    s_ood = (
        0.4 * float(val_ood_overall["mean"])
        + 0.3 * float(val_ood_overall["median"])
        + 0.3 * float(val_ood_overall["p95"])
    )
    return 0.35 * s_in + 0.65 * s_ood


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_and_log_test_run(
    ckpt_path: Path,
    ckpt_hash: str,
    split: str,
    arch: str,
    overall: dict[str, float],
) -> None:
    TEST_RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    if TEST_RUNS_LOG.exists():
        for line in TEST_RUNS_LOG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("checkpoint_sha256") == ckpt_hash and rec.get("split") == split:
                raise RuntimeError(
                    f"Intégrité : le checkpoint {ckpt_hash[:12]} a déjà été évalué sur {split}."
                )
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_path.relative_to(ROOT_DIR).as_posix()),
        "checkpoint_sha256": ckpt_hash,
        "arch": arch,
        "split": split,
        "overall": overall,
    }
    with TEST_RUNS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_eval_buckets(split: str) -> dict[tuple[int, int], dict[str, Any]]:
    """Charge et pré-normalise un split d'évaluation en mémoire CPU."""
    spec = SPLIT_SPECS[split]
    split_dir = DATA_DIR / split
    buckets: dict[tuple[int, int], dict[str, Any]] = {}
    for m, n in spec["sizes"]:
        npz_path = split_dir / f"m{m}_n{n}.npz"
        with np.load(npz_path, allow_pickle=False) as d:
            A_raw = d["A"]
            B_raw = d["B"]
            fam_arr = d["family"].copy()
            has_eqs = "eq_x" in d and "eq_y" in d and "eq_count" in d
            eq_x_arr = d["eq_x"].copy() if has_eqs else None
            eq_y_arr = d["eq_y"].copy() if has_eqs else None
            eq_cnt_arr = d["eq_count"].copy() if has_eqs else None

        n_items = A_raw.shape[0]
        A_norm = np.empty_like(A_raw, dtype=np.float32)
        B_norm = np.empty_like(B_raw, dtype=np.float32)
        A_norm_64 = np.empty_like(A_raw, dtype=np.float64)
        B_norm_64 = np.empty_like(B_raw, dtype=np.float64)
        for i in range(n_items):
            an, bn = normalize_game(A_raw[i], B_raw[i])
            A_norm_64[i] = an
            B_norm_64[i] = bn
            A_norm[i] = an.astype(np.float32)
            B_norm[i] = bn.astype(np.float32)

        buckets[(m, n)] = {
            "A32": A_norm,
            "B32": B_norm,
            "A64": A_norm_64,
            "B64": B_norm_64,
            "family": fam_arr,
            "eq_x": eq_x_arr,
            "eq_y": eq_y_arr,
            "eq_count": eq_cnt_arr,
        }
    return buckets


@torch.no_grad()
def evaluate_model_on_split(
    model: torch.nn.Module,
    split: str,
    device: torch.device,
    batch_cells: int = 16384,
    use_amp: bool = False,
    cached_buckets: dict[tuple[int, int], dict[str, Any]] | None = None,
    compute_eq_dist: bool = True,
    verify_frozen: bool = True,
) -> dict[str, Any]:
    """Évalue un modèle sur toutes les tailles d'un split en respectant la mémoire VRAM."""
    if verify_frozen and check_frozen() != 0:
        raise RuntimeError("Vérification check_frozen.py échouée : arrêt immédiat.")

    model.eval()
    buckets = cached_buckets if cached_buckets is not None else load_eval_buckets(split)

    eps_parts: list[np.ndarray] = []
    r1_parts: list[np.ndarray] = []
    r2_parts: list[np.ndarray] = []
    sizes_all: list[tuple[int, int]] = []
    fam_parts: list[np.ndarray] = []
    dist_all: list[float] = []

    for (m, n), item in buckets.items():
        A_norm = item["A32"]
        B_norm = item["B32"]
        A_norm_64 = item["A64"]
        B_norm_64 = item["B64"]
        fam_arr = item["family"]
        eq_x_arr = item["eq_x"]
        eq_y_arr = item["eq_y"]
        eq_cnt_arr = item["eq_count"]

        n_items = A_norm.shape[0]
        bs = max(1, min(512, batch_cells // (m * n)))
        preds_x = np.empty((n_items, m), dtype=np.float64)
        preds_y = np.empty((n_items, n), dtype=np.float64)

        idx = 0
        while idx < n_items:
            cur_bs = min(bs, n_items - idx)
            try:
                At = torch.from_numpy(A_norm[idx : idx + cur_bs]).to(device, non_blocking=True)
                Bt = torch.from_numpy(B_norm[idx : idx + cur_bs]).to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=(use_amp and device.type == "cuda"),
                ):
                    px, py = model(At, Bt)
                preds_x[idx : idx + cur_bs] = px.float().cpu().numpy().astype(np.float64)
                preds_y[idx : idx + cur_bs] = py.float().cpu().numpy().astype(np.float64)
                idx += cur_bs
            except torch.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                bs = max(1, bs // 2)

        u = np.einsum("bmn,bn->bm", A_norm_64, preds_y)
        w = np.einsum("bmn,bm->bn", B_norm_64, preds_x)
        r1_vec = u.max(axis=1) - (preds_x * u).sum(axis=1)
        r2_vec = w.max(axis=1) - (preds_y * w).sum(axis=1)
        eps_vec = r1_vec + r2_vec

        eps_parts.append(eps_vec)
        r1_parts.append(r1_vec)
        r2_parts.append(r2_vec)
        fam_parts.append(fam_arr)
        sizes_all.extend([(m, n)] * n_items)

        if compute_eq_dist and eq_x_arr is not None and eq_y_arr is not None and eq_cnt_arr is not None:
            for i in range(n_items):
                dist_all.append(
                    nearest_equilibrium_distance(
                        preds_x[i], preds_y[i], eq_x_arr[i], eq_y_arr[i], int(eq_cnt_arr[i])
                    )
                )
        else:
            dist_all.extend([float("nan")] * n_items)

    return aggregate_metrics(
        np.concatenate(eps_parts),
        sizes=sizes_all,
        families=np.concatenate(fam_parts),
        r1_values=np.concatenate(r1_parts),
        r2_values=np.concatenate(r2_parts),
        dist_values=dist_all,
    )


def evaluate_checkpoint(
    ckpt_path: Path,
    splits: list[str],
    batch_cells: int = 16384,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Charge un checkpoint, vérifie FROZEN.sha256 et évalue sur les splits demandés."""
    if check_frozen() != 0:
        raise RuntimeError("Vérification check_frozen.py échouée : arrêt immédiat.")

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    model = build_model_from_config(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    ckpt_hash = file_sha256(ckpt_path)
    out: dict[str, Any] = {
        "checkpoint": str(ckpt_path.relative_to(ROOT_DIR).as_posix()),
        "checkpoint_sha256": ckpt_hash,
        "config": config,
        "splits": {},
    }

    for sp in splits:
        if sp in {"test_in", "test_ood"}:
            # Vérification préalable avant toute évaluation test
            if TEST_RUNS_LOG.exists():
                for line in TEST_RUNS_LOG.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("checkpoint_sha256") == ckpt_hash and rec.get("split") == sp:
                        raise RuntimeError(
                            f"Refus : {ckpt_path.name} ({ckpt_hash[:12]}) déjà évalué sur {sp}."
                        )

        res = evaluate_model_on_split(model, sp, device=device, batch_cells=batch_cells)
        out["splits"][sp] = res
        if sp in {"test_in", "test_ood"}:
            _check_and_log_test_run(ckpt_path, ckpt_hash, sp, config["arch"], res["overall"])

    if "val_in" in out["splits"] and "val_ood" in out["splits"]:
        out["selection_score"] = compute_selection_score(
            out["splits"]["val_in"]["overall"],
            out["splits"]["val_ood"]["overall"],
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Évaluation d'un checkpoint Nash.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["val_in", "val_ood"])
    parser.add_argument("--batch-cells", type=int, default=16384)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_model_on_split if False else evaluate_checkpoint(
        args.ckpt, args.splits, batch_cells=args.batch_cells
    )
    print(json.dumps({k: v["overall"] for k, v in res["splits"].items()}, indent=2))
    if "selection_score" in res:
        print(f"selection_score = {res['selection_score']:.6f}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
