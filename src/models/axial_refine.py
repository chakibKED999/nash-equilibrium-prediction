"""AxialRefine : backbone Axial Attention + blocs neuronaux itératifs de raffinement."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.axial import AxialNashTransformer
from src.models.common import masked_softmax


def _hinge2_logit_gradients(
    A_norm: torch.Tensor,
    B_norm: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    row_mask: torch.Tensor,
    col_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcule les gains espérés, regrets et gradients différentiables hinge²."""
    # Calcul en fp32 pour une précision stable sous autocast
    A_f = A_norm.float()
    B_f = B_norm.float()
    x_f = x.float()
    y_f = y.float()

    u = torch.einsum("bmn,bn->bm", A_f, y_f)
    w = torch.einsum("bmn,bm->bn", B_f, x_f)
    v1 = (x_f * u.masked_fill(~row_mask, 0.0)).sum(dim=1, keepdim=True)
    v2 = (y_f * w.masked_fill(~col_mask, 0.0)).sum(dim=1, keepdim=True)

    r = F.relu(u - v1).masked_fill(~row_mask, 0.0)
    s = F.relu(w - v2).masked_fill(~col_mask, 0.0)

    sum_r = r.sum(dim=1, keepdim=True)
    sum_s = s.sum(dim=1, keepdim=True)

    By = torch.einsum("bmn,bn->bm", B_f, y_f)
    ATx = torch.einsum("bmn,bm->bn", A_f, x_f)
    Bs = torch.einsum("bmn,bn->bm", B_f, s)
    ATr = torch.einsum("bmn,bm->bn", A_f, r)

    g_x = -2.0 * sum_r * u + 2.0 * (Bs - sum_s * By)
    g_y = 2.0 * (ATr - sum_r * ATx) - 2.0 * sum_s * w

    g_theta = x_f * (g_x - (x_f * g_x).sum(dim=1, keepdim=True))
    g_phi = y_f * (g_y - (y_f * g_y).sum(dim=1, keepdim=True))
    return (
        g_theta.masked_fill(~row_mask, 0.0),
        g_phi.masked_fill(~col_mask, 0.0),
        (u - v1).masked_fill(~row_mask, 0.0),
        (w - v2).masked_fill(~col_mask, 0.0),
        r,
        s,
    )


class AxialRefineNash(nn.Module):
    """Prédiction directe d'équilibre par attention axiale + K couches de raffinement neuronal."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 6,
        n_refine: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_refine = n_refine
        self.backbone = AxialNashTransformer(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        # Paramètres par étape de raffinement : pas appris sur le gradient et correction neuronale
        self.step_raw = nn.Parameter(torch.full((n_refine,), 1.0))
        self.corr_raw = nn.Parameter(torch.full((n_refine,), -2.0))

        # Réseaux partagés d'ajustement des logits conditionnés par le contexte axial + géométrie
        in_step_dim = d_model + 4
        self.row_refine_mlp = nn.Sequential(
            nn.Linear(in_step_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.col_refine_mlp = nn.Sequential(
            nn.Linear(in_step_dim, d_model // 2),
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
        theta, phi, R_ctx, C_ctx, row_mask, col_mask = self.backbone.encode(
            A_norm, B_norm, row_mask=row_mask, col_mask=col_mask
        )
        theta = theta.float()
        phi = phi.float()

        for k in range(self.n_refine):
            x = masked_softmax(theta, row_mask, dim=-1)
            y = masked_softmax(phi, col_mask, dim=-1)
            g_th, g_ph, adv_x, adv_y, r, s = _hinge2_logit_gradients(
                A_norm, B_norm, x, y, row_mask, col_mask
            )

            row_feat = torch.cat(
                [R_ctx.float(), x.unsqueeze(-1), adv_x.unsqueeze(-1), r.unsqueeze(-1), g_th.unsqueeze(-1)],
                dim=-1,
            )
            col_feat = torch.cat(
                [C_ctx.float(), y.unsqueeze(-1), adv_y.unsqueeze(-1), s.unsqueeze(-1), g_ph.unsqueeze(-1)],
                dim=-1,
            )

            delta_th = self.row_refine_mlp(row_feat).squeeze(-1)
            delta_ph = self.col_refine_mlp(col_feat).squeeze(-1)

            alpha = F.softplus(self.step_raw[k])
            beta = torch.sigmoid(self.corr_raw[k])
            # Mise à jour différentiable bornée pour éviter toute divergence
            theta = theta - alpha * torch.clamp(g_th, -5.0, 5.0) + beta * delta_th
            phi = phi - alpha * torch.clamp(g_ph, -5.0, 5.0) + beta * delta_ph
            # Recentrage des logits valides (invariant par translation pour softmax)
            n_r = row_mask.sum(dim=1, keepdim=True).clamp_min(1).to(theta.dtype)
            n_c = col_mask.sum(dim=1, keepdim=True).clamp_min(1).to(phi.dtype)
            theta = theta - theta.masked_fill(~row_mask, 0.0).sum(dim=1, keepdim=True) / n_r
            phi = phi - phi.masked_fill(~col_mask, 0.0).sum(dim=1, keepdim=True) / n_c

        x = masked_softmax(theta, row_mask, dim=-1)
        y = masked_softmax(phi, col_mask, dim=-1)
        return x, y
