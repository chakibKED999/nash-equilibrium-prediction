"""Architecture 2D Axial Attention équivariante aux permutations pour jeux bimatriciels."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common import extract_cell_features, masked_softmax


class MaskedAxisAttention(nn.Module):
    """Attention multi-têtes le long d'une dimension (lignes ou colonnes) avec masque."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) doit être divisible par n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        # x: (B_grp, L, D), key_mask: (B_grp, L) bool
        b_grp, length, _ = x.shape
        qkv = self.qkv(x).view(b_grp, length, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B_grp, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        # Calcul du softmax en fp32 pour la stabilité numérique sous autocast fp16
        scores_fp32 = scores.float()
        kmask = key_mask.unsqueeze(1).unsqueeze(2)  # (B_grp, 1, 1, L)
        scores_fp32 = scores_fp32.masked_fill(~kmask, -1e9)
        attn = F.softmax(scores_fp32, dim=-1).to(v.dtype)
        attn = self.drop(attn)

        out = torch.matmul(attn, v)  # (B_grp, H, L, Dh)
        out = out.transpose(1, 2).contiguous().view(b_grp, length, self.d_model)
        return self.out_proj(out)


class AxialBlock(nn.Module):
    """Bloc d'attention axiale (lignes puis colonnes) + FFN résiduel."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_row = nn.LayerNorm(d_model)
        self.row_attn = MaskedAxisAttention(d_model, n_heads, dropout=dropout)

        self.norm_col = nn.LayerNorm(d_model)
        self.col_attn = MaskedAxisAttention(d_model, n_heads, dropout=dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        H: torch.Tensor,
        row_mask: torch.Tensor,
        col_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, m, n, d = H.shape
        valid_rc = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)

        # Attention le long des colonnes pour chaque ligne i
        h_r = self.norm_row(H).reshape(b * m, n, d)
        cm_rep = col_mask.unsqueeze(1).expand(b, m, n).reshape(b * m, n)
        H = H + self.row_attn(h_r, cm_rep).reshape(b, m, n, d)
        H = H.masked_fill(~valid_rc.unsqueeze(-1), 0.0)

        # Attention le long des lignes pour chaque colonne j
        h_c = self.norm_col(H).transpose(1, 2).reshape(b * n, m, d)
        rm_rep = row_mask.unsqueeze(1).expand(b, n, m).reshape(b * n, m)
        H = H + self.col_attn(h_c, rm_rep).reshape(b, n, m, d).transpose(1, 2)
        H = H.masked_fill(~valid_rc.unsqueeze(-1), 0.0)

        # FFN cellule par cellule
        H = H + self.ffn(self.norm_ffn(H))
        return H.masked_fill(~valid_rc.unsqueeze(-1), 0.0)


class AxialNashTransformer(nn.Module):
    """Transformer 2D à attention axiale sur la grille (m, n) des gains."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(12, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.blocks = nn.ModuleList(
            [AxialBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.row_pool_attn = nn.Linear(d_model, 1)
        self.col_pool_attn = nn.Linear(d_model, 1)

        self.row_ctx = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.col_ctx = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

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

    def encode(
        self,
        A_norm: torch.Tensor,
        B_norm: torch.Tensor,
        row_mask: torch.Tensor | None = None,
        col_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode le jeu et retourne (logits_x, logits_y, R_ctx, C_ctx, row_mask, col_mask)."""
        b, m, n = A_norm.shape
        device = A_norm.device
        if row_mask is None:
            row_mask = torch.ones((b, m), dtype=torch.bool, device=device)
        if col_mask is None:
            col_mask = torch.ones((b, n), dtype=torch.bool, device=device)
        valid_rc = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)

        feats = extract_cell_features(A_norm, B_norm, row_mask, col_mask)
        H = self.in_proj(feats).masked_fill(~valid_rc.unsqueeze(-1), 0.0)
        for blk in self.blocks:
            H = blk(H, row_mask, col_mask)

        # Pooling invariant à la taille vers les lignes et colonnes
        n_cols = col_mask.sum(dim=1, keepdim=True).clamp_min(1).to(H.dtype).unsqueeze(-1)
        r_mean = H.sum(dim=2) / n_cols
        w_r = masked_softmax(self.row_pool_attn(H).squeeze(-1), valid_rc, dim=2)
        r_att = torch.einsum("bmn,bmnd->bmd", w_r, H)
        R_ctx = self.row_ctx(torch.cat([r_mean, r_att], dim=-1)).masked_fill(~row_mask.unsqueeze(-1), 0.0)

        n_rows = row_mask.sum(dim=1, keepdim=True).clamp_min(1).to(H.dtype).unsqueeze(-1)
        c_mean = H.sum(dim=1) / n_rows
        w_c = masked_softmax(self.col_pool_attn(H).squeeze(-1), valid_rc, dim=1)
        c_att = torch.einsum("bmn,bmnd->bnd", w_c, H)
        C_ctx = self.col_ctx(torch.cat([c_mean, c_att], dim=-1)).masked_fill(~col_mask.unsqueeze(-1), 0.0)

        logits_x = self.row_head(R_ctx).squeeze(-1)
        logits_y = self.col_head(C_ctx).squeeze(-1)
        return logits_x, logits_y, R_ctx, C_ctx, row_mask, col_mask

    def forward(
        self,
        A_norm: torch.Tensor,
        B_norm: torch.Tensor,
        row_mask: torch.Tensor | None = None,
        col_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_x, logits_y, _, _, row_mask, col_mask = self.encode(
            A_norm, B_norm, row_mask=row_mask, col_mask=col_mask
        )
        x = masked_softmax(logits_x, row_mask, dim=-1)
        y = masked_softmax(logits_y, col_mask, dim=-1)
        return x, y
