"""Spatiotemporal encoders (R(2+1)D, Factorized ViViT, 2D channel-stack baseline) and TAP pretraining."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatioTemporalR2Plus1DBlock(nn.Module):
    """Factorized (2+1)D residual block: spatial 2D conv followed by temporal 1D conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        spatial_stride: int = 1,
        temporal_stride: int = 1,
    ) -> None:
        super().__init__()
        mid_channels = max(in_channels, out_channels)
        # Spatial convolution (1 x 3 x 3)
        self.spatial_conv = nn.Conv3d(
            in_channels,
            mid_channels,
            kernel_size=(1, 3, 3),
            stride=(1, spatial_stride, spatial_stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.spatial_bn = nn.BatchNorm3d(mid_channels)

        # Temporal convolution (3 x 1 x 1)
        self.temporal_conv = nn.Conv3d(
            mid_channels,
            out_channels,
            kernel_size=(3, 1, 1),
            stride=(temporal_stride, 1, 1),
            padding=(1, 0, 0),
            bias=False,
        )
        self.temporal_bn = nn.BatchNorm3d(out_channels)
        self.act = nn.GELU()

        if in_channels != out_channels or spatial_stride != 1 or temporal_stride != 1:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(temporal_stride, spatial_stride, spatial_stride),
                    bias=False,
                ),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.spatial_bn(self.spatial_conv(x)))
        out = self.temporal_bn(self.temporal_conv(out))
        return self.act(out + residual)


class R2Plus1DEncoder(nn.Module):
    """Factorized 3D spatiotemporal CNN (R(2+1)D) over FOV time-lapse sequences.

    Exposes `last_feature_map` for Grad-CAM spatial-temporal attribution auditing.
    """

    def __init__(self, in_channels: int = 1, embed_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = SpatioTemporalR2Plus1DBlock(32, 64, spatial_stride=2, temporal_stride=1)
        self.stage2 = SpatioTemporalR2Plus1DBlock(64, 96, spatial_stride=2, temporal_stride=1)
        self.stage3 = SpatioTemporalR2Plus1DBlock(96, embed_dim, spatial_stride=2, temporal_stride=1)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.last_feature_map: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, capture_feature_map: bool = False) -> torch.Tensor:
        """Encode FOV sequences `(N, T, C, H, W)` into `(N, embed_dim)`."""
        n, t, c, h, w = x.shape
        # Spatial stem runs per frame (compatible with 2D IFM LoRA adapters!)
        stem_out = self.stem(x.reshape(n * t, c, h, w))
        _, c_s, h_s, w_s = stem_out.shape
        feat_3d = stem_out.reshape(n, t, c_s, h_s, w_s).permute(0, 2, 1, 3, 4).contiguous()  # (N, C, T, H', W')

        feat_3d = self.stage1(feat_3d)
        feat_3d = self.stage2(feat_3d)
        feat_3d = self.stage3(feat_3d)

        if capture_feature_map:
            if feat_3d.requires_grad:
                feat_3d.retain_grad()
            self.last_feature_map = feat_3d

        pooled = feat_3d.mean(dim=(-3, -2, -1))  # Global spatiotemporal average pooling
        return self.norm(self.proj(pooled))


class FactorizedViViTEncoder(nn.Module):
    """Factorized spatial-then-temporal Video Vision Transformer (ViViT) for live-cell sequences."""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 128,
        patch_size: int = 8,
        num_heads: int = 4,
        spatial_layers: int = 2,
        temporal_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.spatial_cls = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.temporal_cls = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        spatial_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_transformer = nn.TransformerEncoder(
            spatial_layer, num_layers=spatial_layers, enable_nested_tensor=False
        )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            temporal_layer, num_layers=temporal_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.last_feature_map: torch.Tensor | None = None

    @staticmethod
    def _sinusoidal_pos(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
        pe = torch.zeros(length, dim, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor, capture_feature_map: bool = False) -> torch.Tensor:
        n, t, c, h, w = x.shape
        patches = self.patch_embed(x.reshape(n * t, c, h, w))  # (N*T, D, Hp, Wp)
        _, d, hp, wp = patches.shape

        if capture_feature_map:
            fmap = patches.reshape(n, t, d, hp, wp).permute(0, 2, 1, 3, 4).contiguous()
            if fmap.requires_grad:
                fmap.retain_grad()
            self.last_feature_map = fmap

        tokens = patches.flatten(2).transpose(1, 2)  # (N*T, Hp*Wp, D)
        s_pe = self._sinusoidal_pos(hp * wp, d, x.device, x.dtype)
        tokens = tokens + s_pe
        cls_s = self.spatial_cls.expand(n * t, -1, -1)
        s_in = torch.cat([cls_s, tokens], dim=1)
        s_out = self.spatial_transformer(s_in)[:, 0]  # (N*T, D)

        t_tokens = s_out.reshape(n, t, d)
        t_pe = self._sinusoidal_pos(t, d, x.device, x.dtype)
        cls_t = self.temporal_cls.expand(n, -1, -1)
        t_in = torch.cat([cls_t, t_tokens + t_pe], dim=1)
        t_out = self.temporal_transformer(t_in)[:, 0]
        return self.norm(t_out)


class ChannelStack2DBaselineEncoder(nn.Module):
    """2D channel-stacking CNN baseline (stacks temporal frames into input channels) for ablation."""

    def __init__(self, num_frames: int = 8, in_channels: int = 1, embed_dim: int = 128) -> None:
        super().__init__()
        stacked_c = num_frames * in_channels
        self.net = nn.Sequential(
            nn.Conv2d(stacked_c, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.last_feature_map: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, capture_feature_map: bool = False) -> torch.Tensor:
        n, t, c, h, w = x.shape
        stacked = x.reshape(n, t * c, h, w)
        feat = self.net(stacked)
        if capture_feature_map:
            fmap = feat.unsqueeze(2)  # (N, D, 1, H', W')
            if fmap.requires_grad:
                fmap.retain_grad()
            self.last_feature_map = fmap
        pooled = feat.mean(dim=(-2, -1))
        return self.norm(self.proj(pooled))


class TimeArrowPretrainer(nn.Module):
    """Self-supervised Time Arrow Prediction (TAP, Gallusser et al. MICCAI 2023).

    Pretrains spatiotemporal encoders on unlabeled 2D+time microscopy videos by predicting
    whether a frame sequence runs in forward chronological order (label=1) or reversed (label=0).
    """

    def __init__(self, encoder: nn.Module, embed_dim: int = 128) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward_loss(self, frames: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Compute TAP binary cross-entropy loss and accuracy on `(B, M_fov, T, C, H, W)` or `(N, T, C, H, W)`."""
        if frames.ndim == 6:
            b, m, t, c, h, w = frames.shape
            seqs = frames.reshape(b * m, t, c, h, w)
        else:
            seqs = frames

        n = seqs.shape[0]
        is_forward = torch.randint(0, 2, (n,), device=seqs.device)
        inputs = seqs.clone()
        rev_mask = is_forward == 0
        if torch.any(rev_mask):
            inputs[rev_mask] = torch.flip(seqs[rev_mask], dims=[1])

        emb = self.encoder(inputs)
        logits = self.head(emb).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, is_forward.float())
        acc = float(((torch.sigmoid(logits) >= 0.5).long() == is_forward).float().mean().item())
        return loss, acc
