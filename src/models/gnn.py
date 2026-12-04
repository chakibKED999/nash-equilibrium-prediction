"""Réseau de neurones sur graphe biparti (lignes <-> colonnes) équivariant aux permutations."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import extract_cell_features, masked_softmax


def _masked_mean_max(
    t: torch.Tensor,
    mask: torch.Tensor,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Agrégation mean + max invariante à la taille sur une dimension masquée."""
    m_exp = mask.unsqueeze(-1)
    t_zero = t.masked_fill(~m_exp, 0.0)
    count = mask.sum(dim=dim, keepdim=True).clamp_min(1).to(t.dtype).unsqueeze(-1)
    mean_v = t_zero.sum(dim=dim) / count.squeeze(dim)

    neg_inf = -1e4 if t.dtype == torch.float16 else -1e9
    t_neg = t.masked_fill(~m_exp, neg_inf)
    max_v = t_neg.amax(dim=dim)
    # Si toute la tranche est masquée (nœud rembourré), remettre à 0
    has_any = mask.any(dim=dim).unsqueeze(-1)
    max_v = torch.where(has_any, max_v, torch.zeros_like(max_v))
    return mean_v, max_v


class BipartiteGNNLayer(nn.Module):
    """Couche de passage de messages sur le graphe biparti complet des stratégies."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.edge_norm = nn.LayerNorm(d_model)

        self.row_attn = nn.Linear(d_model, 1)
        self.col_attn = nn.Linear(d_model, 1)

        self.row_mlp = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.row_norm = nn.LayerNorm(d_model)

        self.col_mlp = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.col_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        E: torch.Tensor,
        R: torch.Tensor,
        C: torch.Tensor,
        row_mask: torch.Tensor,
        col_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, m, n, d = E.shape
        valid_rc = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)

        r_exp = R.unsqueeze(2).expand(b, m, n, d)
        c_exp = C.unsqueeze(1).expand(b, m, n, d)
        E_new = self.edge_norm(E + self.edge_mlp(torch.cat([E, r_exp, c_exp], dim=-1)))
        E_new = E_new.masked_fill(~valid_rc.unsqueeze(-1), 0.0)

        # Agrégation vers les nœuds lignes (sur j) : mean, max, attention pondérée
        msg_to_row = E_new + c_exp
        r_mean, r_max = _masked_mean_max(msg_to_row, valid_rc, dim=2)
        w_r = masked_softmax(self.row_attn(msg_to_row).squeeze(-1), valid_rc, dim=2)
        r_att = torch.einsum("bmn,bmnd->bmd", w_r, msg_to_row)
        R_new = self.row_norm(R + self.row_mlp(torch.cat([R, r_mean, r_max, r_att], dim=-1)))
        R_new = R_new.masked_fill(~row_mask.unsqueeze(-1), 0.0)

        # Agrégation vers les nœuds colonnes (sur i)
        r_new_exp = R_new.unsqueeze(2).expand(b, m, n, d)
        msg_to_col = E_new + r_new_exp
        c_mean, c_max = _masked_mean_max(msg_to_col, valid_rc, dim=1)
        w_c = masked_softmax(self.col_attn(msg_to_col).squeeze(-1), valid_rc, dim=1)
        c_att = torch.einsum("bmn,bmnd->bnd", w_c, msg_to_col)
        C_new = self.col_norm(C + self.col_mlp(torch.cat([C, c_mean, c_max, c_att], dim=-1)))
        C_new = C_new.masked_fill(~col_mask.unsqueeze(-1), 0.0)

        return E_new, R_new, C_new


class BipartiteGNNNash(nn.Module):
    """GNN biparti invariant à la taille et équivariant aux permutations."""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.edge_in = nn.Sequential(
            nn.Linear(12, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.row_init = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model))
        self.col_init = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model))

        self.layers = nn.ModuleList(
            [BipartiteGNNLayer(d_model=d_model, dropout=dropout) for _ in range(n_layers)]
        )
        self.row_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.col_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        A_norm: torch.Tensor,
        B_norm: torch.Tensor,
        row_mask: torch.Tensor | None = None,
        col_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, m, n = A_norm.shape
        device = A_norm.device
        if row_mask is None:
            row_mask = torch.ones((b, m), dtype=torch.bool, device=device)
        if col_mask is None:
            col_mask = torch.ones((b, n), dtype=torch.bool, device=device)
        valid_rc = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)

        feats = extract_cell_features(A_norm, B_norm, row_mask, col_mask)
        E = self.edge_in(feats).masked_fill(~valid_rc.unsqueeze(-1), 0.0)

        r_mean, r_max = _masked_mean_max(E, valid_rc, dim=2)
        c_mean, c_max = _masked_mean_max(E, valid_rc, dim=1)
        R = self.row_init(torch.cat([r_mean, r_max], dim=-1)).masked_fill(~row_mask.unsqueeze(-1), 0.0)
        C = self.col_init(torch.cat([c_mean, c_max], dim=-1)).masked_fill(~col_mask.unsqueeze(-1), 0.0)

        for layer in self.layers:
            E, R, C = layer(E, R, C, row_mask, col_mask)

        logits_x = self.row_head(R).squeeze(-1)
        logits_y = self.col_head(C).squeeze(-1)
        x = masked_softmax(logits_x, row_mask, dim=-1)
        y = masked_softmax(logits_y, col_mask, dim=-1)
        return x, y
