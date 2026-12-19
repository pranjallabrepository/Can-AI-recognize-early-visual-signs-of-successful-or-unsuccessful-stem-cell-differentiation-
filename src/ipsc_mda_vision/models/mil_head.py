"""Attention-Based Multiple Instance Learning (MIL) well-level aggregator.

Overcomes the Day 11/16 enzymatic replating discontinuity by aggregating multi-FOV
spatiotemporal embeddings within a well without requiring uninterrupted single-cell tracking.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionMIL(nn.Module):
    """Gated Attention MIL pooling across `M_fov` fields of view in a culture well."""

    def __init__(self, embed_dim: int = 128, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.attention_v = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
        )
        self.attention_u = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.attention_w = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        fov_embeddings: torch.Tensor,
        fov_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `(B, M_fov, D)` FOV embeddings into `(B, D)` well embeddings + `(B, M_fov)` weights."""
        gated = self.attention_v(fov_embeddings) * self.attention_u(fov_embeddings)
        scores = self.attention_w(self.dropout(gated)).squeeze(-1)  # (B, M_fov)

        if fov_mask is not None:
            scores = scores.masked_fill(~fov_mask.bool(), float("-inf"))

        attn_weights = F.softmax(scores, dim=1)  # (B, M_fov)
        well_emb = torch.bmm(attn_weights.unsqueeze(1), fov_embeddings).squeeze(1)  # (B, D)
        return self.out_norm(well_emb), attn_weights
