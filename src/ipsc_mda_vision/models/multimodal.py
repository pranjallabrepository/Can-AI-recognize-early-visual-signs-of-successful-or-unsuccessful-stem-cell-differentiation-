"""Multimodal fusion for bridging the optical observability ceiling at the STN/A9 fork.

Combines well-level live-cell video embeddings with non-destructive spent-media
metabolomics/secretomics or sparse Day 11 APCDD1/EN1 FACS anchors when brightfield
dynamics alone hit an optical observability ceiling.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultimodalTrajectoryFusion(nn.Module):
    """Gated residual fusion of live-cell video embeddings and sparse molecular/secretomic anchors."""

    def __init__(self, embed_dim: int = 128, aux_dim: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.aux_encoder = nn.Sequential(
            nn.Linear(aux_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(
        self,
        video_emb: torch.Tensor,
        aux_anchors: torch.Tensor | None = None,
        aux_available_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse `(B, D)` video embedding with `(B, aux_dim)` sparse non-destructive anchors."""
        if aux_anchors is None:
            return video_emb

        aux_emb = self.aux_encoder(aux_anchors)
        if aux_available_mask is not None:
            mask = aux_available_mask.float().view(-1, 1)
            aux_emb = aux_emb * mask

        combined = torch.cat([video_emb, aux_emb], dim=-1)
        g = self.gate(combined)
        fused = self.out_proj(combined)
        out = video_emb + g * fused

        if aux_available_mask is not None:
            mask = aux_available_mask.float().view(-1, 1)
            out = mask * out + (1.0 - mask) * video_emb
        return out
