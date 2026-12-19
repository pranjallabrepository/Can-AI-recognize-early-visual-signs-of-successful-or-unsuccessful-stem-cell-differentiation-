"""Confounder auditing: Rank-to-Group (RTG), spatiotemporal Grad-CAM, and cellular attribution checks."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import pairwise_distances

from ipsc_mda_vision.preprocessing.spectral_features import compute_fourier_structure_factor


def compute_rank_to_group_score(
    embeddings: np.ndarray,
    group_labels: Sequence[str],
) -> dict[str, float]:
    """Compute Rank-to-Group (RTG) confounder audit score on latent embeddings.

    For each sample, computes the mean normalized rank (in `[0, 1]`) of same-group neighbors
    in cosine-distance space:
      - `rtg_mean ~ 0.50`: Group identity (e.g., donor or batch) is well-mixed / unconfounded.
      - `rtg_mean << 0.50`: Same-donor or same-batch samples cluster tightly (confounder leakage!).

    Also reports 1-nearest-neighbor same-group retrieval rate (`nn1_group_match`).
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(list(group_labels))
    n = len(emb)
    if n < 3:
        return {"rtg_mean": 0.5, "nn1_group_match": 0.0}

    dists = pairwise_distances(emb, metric="cosine")
    np.fill_diagonal(dists, np.inf)

    rtg_values: list[float] = []
    nn1_hits: list[float] = []
    for i in range(n):
        order = np.argsort(dists[i])
        # Exclude self (last because diag=inf)
        neighbors = order[:-1]
        same_group = labels[neighbors] == labels[i]
        if not np.any(same_group):
            continue
        ranks = (np.where(same_group)[0] + 1) / max(len(neighbors), 1)
        rtg_values.append(float(ranks.mean()))
        nn1_hits.append(float(same_group[0]))

    return {
        "rtg_mean": float(np.mean(rtg_values)) if rtg_values else 0.5,
        "nn1_group_match": float(np.mean(nn1_hits)) if nn1_hits else 0.0,
    }


def compute_spatiotemporal_gradcam(
    model: torch.nn.Module,
    frames: torch.Tensor,
    target: str = "tier1",
    target_class: int = 1,
    aux_anchors: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute 3D spatiotemporal Grad-CAM heatmaps `(B, M_fov, T, H, W)` normalized to `[0, 1]`."""
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    b, m_fov, t, c, h, w = frames.shape
    with torch.enable_grad():
        inp = frames.detach().clone().requires_grad_(True)
        out = model(inp, aux_anchors=aux_anchors, capture_feature_map=True)
        fmap = model.fov_encoder.last_feature_map  # type: ignore[attr-defined]
        if fmap is None:
            raise RuntimeError("Encoder did not capture feature map for Grad-CAM.")

        if target == "tier1":
            score = out["tier1_logits"].sum()
        elif target == "tier2":
            score = out["tier2_logits"][:, target_class].sum()
        elif target == "tier3_en1":
            score = out["tier3_en1_apcdd1"].sum()
        else:
            score = out["tier3_a9_mean"].sum()

        grads = torch.autograd.grad(score, fmap, retain_graph=False)[0]  # (B*M, C_f, T', H', W')
        weights = grads.mean(dim=(-3, -2, -1), keepdim=True)
        cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))  # (B*M, 1, T', H', W')
        cam_up = F.interpolate(cam, size=(t, h, w), mode="trilinear", align_corners=False)
        cam_np = cam_up.squeeze(1).detach().cpu().numpy().reshape(b, m_fov, t, h, w)

    # Normalize each FOV heatmap cleanly to [0, 1]
    for i in range(b):
        for j in range(m_fov):
            vmax = float(cam_np[i, j].max())
            if vmax > 1e-8:
                cam_np[i, j] /= vmax

    if was_training:
        model.train()
    return cam_np.astype(np.float32)


def audit_cellular_attribution(
    frames: np.ndarray,
    gradcam_maps: np.ndarray,
    pixel_size_um: float = 1.24,
) -> dict[str, float]:
    """Audit whether Grad-CAM mass concentrates on cellular colonies rather than empty background/edges."""
    # Foreground cellular mask estimated via high-frequency gradient / deviation from plate background
    if frames.ndim == 6:
        img = frames[:, :, :, 0]
    elif frames.ndim == 5:
        img = frames[:, :, 0]
    else:
        img = frames
    bg = np.percentile(img, 75, axis=(-2, -1), keepdims=True)
    cell_mask = (np.abs(img - bg) > 0.05).astype(np.float32)

    h, w = img.shape[-2], img.shape[-1]
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    border_mask = ((yy ** 2 + xx ** 2) > 0.85).astype(np.float32)

    cam_sum = np.maximum(gradcam_maps.sum(), 1e-8)
    foreground_mass_ratio = float((gradcam_maps * cell_mask).sum() / cam_sum)
    border_mass_ratio = float((gradcam_maps * border_mask).sum() / cam_sum)

    _, _, dominant_spacing_um = compute_fourier_structure_factor(img, pixel_size_um=pixel_size_um)
    return {
        "foreground_attribution_ratio": foreground_mass_ratio,
        "meniscus_border_attribution_ratio": border_mass_ratio,
        "dominant_fourier_spacing_um": dominant_spacing_um,
    }
