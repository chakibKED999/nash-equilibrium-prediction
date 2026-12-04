"""Utilitaires partagés, extraction de primitives invariantes et fonctions de perte."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import exploitability_torch, normalize_torch, regrets_torch


def masked_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """Softmax masqué sur la dimension stratégique (calculé en fp32 pour la stabilité)."""
    orig_dtype = logits.dtype
    logits_f = logits.float()
    if mask is not None:
        logits_f = logits_f.masked_fill(~mask, -1e9)
    probs = F.softmax(logits_f, dim=dim)
    if mask is not None:
        probs = probs * mask.to(probs.dtype)
        denom = probs.sum(dim=dim, keepdim=True).clamp_min(1e-12)
        probs = probs / denom
    return probs.to(orig_dtype)


def extract_cell_features(
    A_norm: torch.Tensor,
    B_norm: torch.Tensor,
    row_mask: torch.Tensor | None = None,
    col_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construit 12 primitives équivariantes par cellule (b, m, n, 12)."""
    b, m, n = A_norm.shape
    device = A_norm.device
    dtype = A_norm.dtype

    if row_mask is None:
        row_mask = torch.ones((b, m), dtype=torch.bool, device=device)
    if col_mask is None:
        col_mask = torch.ones((b, n), dtype=torch.bool, device=device)

    valid_rc = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)
    A_v = A_norm.masked_fill(~valid_rc, 0.0)
    B_v = B_norm.masked_fill(~valid_rc, 0.0)

    n_rows = row_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype).unsqueeze(2)  # (b,1,1)
    n_cols = col_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype).unsqueeze(1)  # (b,1,1)

    # Moyennes et maximums sur les lignes (meilleure réponse de J1 contre colonne j)
    neg_inf = -1e4 if dtype == torch.float16 else -1e9
    a_col_mean = A_v.sum(dim=1, keepdim=True) / n_rows
    b_col_mean = B_v.sum(dim=1, keepdim=True) / n_rows
    a_col_max = A_norm.masked_fill(~valid_rc, neg_inf).amax(dim=1, keepdim=True)
    a_col_max = torch.where(col_mask.unsqueeze(1), a_col_max, torch.zeros_like(a_col_max))

    # Moyennes et maximums sur les colonnes (meilleure réponse de J2 contre ligne i)
    a_row_mean = A_v.sum(dim=2, keepdim=True) / n_cols
    b_row_mean = B_v.sum(dim=2, keepdim=True) / n_cols
    b_row_max = B_norm.masked_fill(~valid_rc, neg_inf).amax(dim=2, keepdim=True)
    b_row_max = torch.where(row_mask.unsqueeze(2), b_row_max, torch.zeros_like(b_row_max))

    regret_row_vs_j = A_v - a_col_max  # <= 0, vaut 0 ssi i est BR à j
    regret_col_vs_i = B_v - b_row_max  # <= 0, vaut 0 ssi j est BR à i

    is_br_row = ((regret_row_vs_j >= -1e-5) & valid_rc).to(dtype)
    is_br_col = ((regret_col_vs_i >= -1e-5) & valid_rc).to(dtype)

    feats = torch.stack(
        [
            A_v,
            B_v,
            regret_row_vs_j,
            regret_col_vs_i,
            A_v - a_col_mean,
            B_v - b_row_mean,
            A_v - a_row_mean,
            B_v - b_col_mean,
            is_br_row,
            is_br_col,
            0.5 * (A_v + B_v),
            A_v - B_v,
        ],
        dim=-1,
    )
    return feats.masked_fill(~valid_rc.unsqueeze(-1), 0.0)


def compute_nash_loss(
    A_norm: torch.Tensor,
    B_norm: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    x_lh: torch.Tensor | None = None,
    y_lh: torch.Tensor | None = None,
    eq_x: torch.Tensor | None = None,
    eq_y: torch.Tensor | None = None,
    eq_count: torch.Tensor | None = None,
    row_mask: torch.Tensor | None = None,
    col_mask: torch.Tensor | None = None,
    loss_mode: str = "hybrid",
    sup_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calcule la perte d'entraînement (exploitabilité + hinge² + meilleur équilibre)."""
    b, m, n = A_norm.shape
    device = A_norm.device
    if row_mask is None:
        row_mask = torch.ones((b, m), dtype=torch.bool, device=device)
    if col_mask is None:
        col_mask = torch.ones((b, n), dtype=torch.bool, device=device)

    u = torch.einsum("bmn,bn->bm", A_norm, y)
    w = torch.einsum("bmn,bm->bn", B_norm, x)
    v1 = (x * u.masked_fill(~row_mask, 0.0)).sum(dim=1, keepdim=True)
    v2 = (y * w.masked_fill(~col_mask, 0.0)).sum(dim=1, keepdim=True)

    r_vec = F.relu(u - v1).masked_fill(~row_mask, 0.0)
    s_vec = F.relu(w - v2).masked_fill(~col_mask, 0.0)

    r1, r2 = regrets_torch(A_norm, B_norm, x, y, row_mask=row_mask, col_mask=col_mask)
    eps = r1 + r2

    n_r = row_mask.sum(dim=1).clamp_min(1).to(A_norm.dtype)
    n_c = col_mask.sum(dim=1).clamp_min(1).to(A_norm.dtype)
    hinge2 = (r_vec.pow(2).sum(dim=1) / n_r) + (s_vec.pow(2).sum(dim=1) / n_c)
    physics_loss = eps.mean() + 2.0 * (r1.pow(2) + r2.pow(2)).mean() + 0.5 * hinge2.mean()

    sup_loss = torch.zeros((), dtype=A_norm.dtype, device=device)
    has_sup = False
    log_x = torch.log(x.clamp_min(1e-8))
    log_y = torch.log(y.clamp_min(1e-8))

    if eq_x is not None and eq_y is not None and eq_count is not None:
        # Perte « meilleur équilibre » sur les jeux m,n <= 5 avec énumération complète
        k_max = eq_x.shape[1]
        ce_x = -(eq_x * log_x.unsqueeze(1)).sum(dim=-1)  # (b, K)
        ce_y = -(eq_y * log_y.unsqueeze(1)).sum(dim=-1)  # (b, K)
        ce_all = ce_x + ce_y
        k_idx = torch.arange(k_max, device=device).unsqueeze(0)
        valid_k = k_idx < eq_count.unsqueeze(1)
        has_enum = eq_count > 0
        ce_masked = ce_all.masked_fill(~valid_k, 1e6)
        best_ce = ce_masked.amin(dim=1)
        if x_lh is not None and y_lh is not None:
            lh_ce = -(x_lh * log_x).sum(dim=1) - (y_lh * log_y).sum(dim=1)
            sup_vec = torch.where(has_enum, best_ce, lh_ce)
        else:
            sup_vec = torch.where(has_enum, best_ce, torch.zeros_like(best_ce))
        sup_loss = sup_vec.mean()
        has_sup = True
    elif x_lh is not None and y_lh is not None:
        sup_vec = -(x_lh * log_x).sum(dim=1) - (y_lh * log_y).sum(dim=1)
        sup_loss = sup_vec.mean()
        has_sup = True

    if loss_mode == "exploitability":
        total = physics_loss
    elif loss_mode == "supervised":
        if not has_sup:
            raise ValueError("loss_mode='supervised' nécessite x_lh/y_lh ou eq_x/eq_y.")
        total = sup_loss
    elif loss_mode == "hybrid":
        total = physics_loss + (sup_weight * sup_loss if has_sup else 0.0)
    else:
        raise ValueError(f"loss_mode inconnu : {loss_mode}")

    metrics = {
        "loss": float(total.detach().item()),
        "eps_mean": float(eps.detach().mean().item()),
        "hinge2": float(hinge2.detach().mean().item()),
        "sup_ce": float(sup_loss.detach().item()),
    }
    return total, metrics
