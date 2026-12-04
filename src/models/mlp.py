"""Modèle de référence MLP à taille fixe avec rembourrage (baseline)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import masked_softmax


class MLPNashBaseline(nn.Module):
    """MLP baseline qui aplatit (A_norm, B_norm) rembourrées jusqu'à max_size x max_size."""

    def __init__(
        self,
        max_size: int = 24,
        hidden_dim: int = 512,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.max_size = max_size
        in_dim = 2 * max_size * max_size + 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2 * max_size),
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
        dtype = A_norm.dtype
        if m > self.max_size or n > self.max_size:
            raise ValueError(
                f"Taille ({m}, {n}) dépasse max_size={self.max_size} du MLP baseline."
            )

        if row_mask is None:
            row_mask = torch.ones((b, m), dtype=torch.bool, device=device)
        if col_mask is None:
            col_mask = torch.ones((b, n), dtype=torch.bool, device=device)

        A_pad = torch.zeros((b, self.max_size, self.max_size), dtype=dtype, device=device)
        B_pad = torch.zeros((b, self.max_size, self.max_size), dtype=dtype, device=device)
        valid_rc = row_mask.unsqueeze(2) & col_mask.unsqueeze(1)
        A_pad[:, :m, :n] = A_norm.masked_fill(~valid_rc, 0.0)
        B_pad[:, :m, :n] = B_norm.masked_fill(~valid_rc, 0.0)

        m_frac = row_mask.sum(dim=1, keepdim=True).to(dtype) / float(self.max_size)
        n_frac = col_mask.sum(dim=1, keepdim=True).to(dtype) / float(self.max_size)
        flat = torch.cat(
            [A_pad.reshape(b, -1), B_pad.reshape(b, -1), m_frac, n_frac], dim=-1
        )
        out = self.net(flat)
        logits_x = out[:, :m]
        logits_y = out[:, self.max_size : self.max_size + n]
        x = masked_softmax(logits_x, row_mask, dim=-1)
        y = masked_softmax(logits_y, col_mask, dim=-1)
        return x, y
