"""End-to-end hierarchical multi-tier dopaminergic differentiation model and loss."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ipsc_mda_vision.config import PipelineConfig
from ipsc_mda_vision.models.encoders import (
    ChannelStack2DBaselineEncoder,
    FactorizedViViTEncoder,
    R2Plus1DEncoder,
)
from ipsc_mda_vision.models.lora import inject_ifm_lora
from ipsc_mda_vision.models.mil_head import GatedAttentionMIL
from ipsc_mda_vision.models.multimodal import MultimodalTrajectoryFusion


class DopaminergicTrajectoryNet(nn.Module):
    """Multi-FOV spatiotemporal MIL network predicting 3 biological feasibility tiers.

    Outputs:
      - `tier1_logits`: Early pluripotency competence / neuralization success (Days 0-7)
      - `tier2_logits`: CHIR99021 WNT regime (0=under/STN, 1=optimal, 2=over/hindbrain) (Days 4-12)
      - `tier3_en1_apcdd1`: Caudal EN1+/APCDD1+ vs. rostral BARHL1+ STN ratio estimate in (0, 1)
      - `tier3_a9_mean`, `tier3_a9_log_var`: Day 40-60 TH+/SOX6+ A9 yield & aleatoric uncertainty
      - `well_embedding`: Latent well representation for Pooled TVN, RTG audits & Hotelling T^2 drift
      - `fov_attention`: Per-FOV MIL attention weights `(B, M_fov)`
      - `reporter_pred`: R&D-only PITX3-GFP longitudinal distillation predictions `(B, T)`
    """

    def __init__(
        self,
        encoder_type: Literal["r2plus1d", "vivit", "2d_stack"] = "r2plus1d",
        in_channels: int = 1,
        num_frames: int = 8,
        embed_dim: int = 128,
        mil_hidden_dim: int = 64,
        dropout: float = 0.2,
        use_ifm_lora: bool = True,
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        aux_anchor_dim: int = 8,
        use_multimodal_fusion: bool = False,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        self.embed_dim = embed_dim
        self.num_frames = num_frames
        self.use_multimodal_fusion = use_multimodal_fusion

        if encoder_type == "r2plus1d":
            self.fov_encoder: nn.Module = R2Plus1DEncoder(in_channels=in_channels, embed_dim=embed_dim)
        elif encoder_type == "vivit":
            self.fov_encoder = FactorizedViViTEncoder(
                in_channels=in_channels, embed_dim=embed_dim, dropout=dropout
            )
        elif encoder_type == "2d_stack":
            self.fov_encoder = ChannelStack2DBaselineEncoder(
                num_frames=num_frames, in_channels=in_channels, embed_dim=embed_dim
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        if use_ifm_lora and encoder_type in {"r2plus1d", "vivit"}:
            # Attach IFM physics LoRA adapters to spatial stem / patch / transformer layers
            if encoder_type == "r2plus1d":
                inject_ifm_lora(self.fov_encoder.stem, rank=lora_rank, alpha=lora_alpha)
                inject_ifm_lora(self.fov_encoder, rank=lora_rank, alpha=lora_alpha, target_names={"proj"})
            else:
                inject_ifm_lora(self.fov_encoder.patch_embed, rank=lora_rank, alpha=lora_alpha)
                inject_ifm_lora(
                    self.fov_encoder.spatial_transformer,
                    rank=lora_rank,
                    alpha=lora_alpha,
                    target_names={"linear1", "linear2"},
                )

        self.mil_aggregator = GatedAttentionMIL(
            embed_dim=embed_dim, hidden_dim=mil_hidden_dim, dropout=dropout
        )
        self.fusion = (
            MultimodalTrajectoryFusion(embed_dim=embed_dim, aux_dim=aux_anchor_dim, dropout=dropout)
            if use_multimodal_fusion
            else None
        )

        # Tier 1: Pluripotency competence / neuralization success
        self.tier1_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )
        # Tier 2: CHIR99021 WNT regime (under / optimal / over)
        self.tier2_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 3),
        )
        # Tier 3a: Day 16 EN1+/APCDD1+ caudal purity
        self.tier3_en1_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )
        # Tier 3b: Day 40-60 TH+/SOX6+ A9 yield + log variance
        self.tier3_a9_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 2),
        )
        # R&D-only reporter distillation head (never required at label-free clinical inference)
        self.reporter_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, num_frames),
        )

    def forward(
        self,
        frames: torch.Tensor,
        aux_anchors: torch.Tensor | None = None,
        aux_available_mask: torch.Tensor | None = None,
        fov_mask: torch.Tensor | None = None,
        capture_feature_map: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass over well bags `(B, M_fov, T, C, H, W)`."""
        b, m_fov, t, c, h, w = frames.shape
        flat_fovs = frames.reshape(b * m_fov, t, c, h, w)
        fov_emb = self.fov_encoder(flat_fovs, capture_feature_map=capture_feature_map)
        fov_emb = fov_emb.reshape(b, m_fov, self.embed_dim)

        well_emb, fov_attention = self.mil_aggregator(fov_emb, fov_mask=fov_mask)
        if self.fusion is not None and self.use_multimodal_fusion:
            fused_emb = self.fusion(well_emb, aux_anchors=aux_anchors, aux_available_mask=aux_available_mask)
        else:
            fused_emb = well_emb

        tier1_logits = self.tier1_head(fused_emb).squeeze(-1)
        tier2_logits = self.tier2_head(fused_emb)
        tier3_en1_apcdd1 = torch.sigmoid(self.tier3_en1_head(fused_emb).squeeze(-1))

        a9_raw = self.tier3_a9_head(fused_emb)
        tier3_a9_mean = torch.sigmoid(a9_raw[:, 0])
        tier3_a9_log_var = a9_raw[:, 1].clamp(-6.0, 2.0)

        reporter_pred = torch.sigmoid(self.reporter_head(well_emb))

        return {
            "tier1_logits": tier1_logits,
            "tier2_logits": tier2_logits,
            "tier3_en1_apcdd1": tier3_en1_apcdd1,
            "tier3_a9_mean": tier3_a9_mean,
            "tier3_a9_log_var": tier3_a9_log_var,
            "well_embedding": well_emb,
            "fused_embedding": fused_emb,
            "fov_attention": fov_attention,
            "reporter_pred": reporter_pred,
        }


class MultiTaskTrajectoryLoss(nn.Module):
    """Joint multi-tier loss with optional R&D genetic reporter distillation."""

    def __init__(
        self,
        tier1_weight: float = 1.0,
        tier2_weight: float = 1.0,
        tier3_en1_weight: float = 0.75,
        tier3_a9_weight: float = 0.75,
        reporter_distill_weight: float = 0.25,
        tier1_pos_weight: float | None = None,
    ) -> None:
        super().__init__()
        self.tier1_weight = tier1_weight
        self.tier2_weight = tier2_weight
        self.tier3_en1_weight = tier3_en1_weight
        self.tier3_a9_weight = tier3_a9_weight
        self.reporter_distill_weight = reporter_distill_weight
        self.register_buffer(
            "pos_weight",
            torch.tensor([tier1_pos_weight], dtype=torch.float32) if tier1_pos_weight is not None else None,
        )

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        device = outputs["tier1_logits"].device
        y1 = batch["tier1_competent"].to(device)
        y2 = batch["tier2_wnt_regime"].to(device)
        y3_en1 = batch["tier3_en1_apcdd1"].to(device)
        y3_a9 = batch["tier3_a9_yield"].to(device)

        l1 = F.binary_cross_entropy_with_logits(
            outputs["tier1_logits"], y1, pos_weight=self.pos_weight
        )
        l2 = F.cross_entropy(outputs["tier2_logits"], y2)
        l3_en1 = F.smooth_l1_loss(outputs["tier3_en1_apcdd1"], y3_en1)

        # Heteroscedastic Gaussian NLL + Smooth L1 stabilization for Day 40-60 A9 yield
        var = torch.exp(outputs["tier3_a9_log_var"])
        sq_err = (outputs["tier3_a9_mean"] - y3_a9) ** 2
        l3_a9 = 0.5 * (sq_err / var + outputs["tier3_a9_log_var"]).mean() + F.smooth_l1_loss(
            outputs["tier3_a9_mean"], y3_a9
        )

        total = (
            self.tier1_weight * l1
            + self.tier2_weight * l2
            + self.tier3_en1_weight * l3_en1
            + self.tier3_a9_weight * l3_a9
        )

        l_rep_val = 0.0
        rep_target = batch.get("reporter_trajectory")
        if rep_target is not None and self.reporter_distill_weight > 0.0:
            rep_target = rep_target.to(device)
            valid = ~torch.isnan(rep_target)
            if torch.any(valid):
                l_rep = F.mse_loss(outputs["reporter_pred"][valid], rep_target[valid])
                total = total + self.reporter_distill_weight * l_rep
                l_rep_val = float(l_rep.item())

        breakdown = {
            "loss_total": float(total.item()),
            "loss_tier1": float(l1.item()),
            "loss_tier2": float(l2.item()),
            "loss_tier3_en1": float(l3_en1.item()),
            "loss_tier3_a9": float(l3_a9.item()),
            "loss_reporter": l_rep_val,
        }
        return total, breakdown


def build_model(cfg: PipelineConfig, encoder_override: str | None = None) -> DopaminergicTrajectoryNet:
    """Instantiate a :class:`DopaminergicTrajectoryNet` from a :class:`PipelineConfig`."""
    enc = encoder_override or cfg.model.encoder_type
    return DopaminergicTrajectoryNet(
        encoder_type=enc,  # type: ignore[arg-type]
        in_channels=cfg.imaging.in_channels,
        num_frames=cfg.imaging.num_frames,
        embed_dim=cfg.model.temporal_dim,
        mil_hidden_dim=cfg.model.mil_hidden_dim,
        dropout=cfg.model.dropout,
        use_ifm_lora=cfg.model.use_ifm_lora,
        lora_rank=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        aux_anchor_dim=cfg.model.aux_anchor_dim,
        use_multimodal_fusion=cfg.model.use_multimodal_fusion,
    )
