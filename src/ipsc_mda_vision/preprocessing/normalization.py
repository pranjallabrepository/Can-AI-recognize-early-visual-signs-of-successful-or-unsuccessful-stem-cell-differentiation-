"""Physics-aware illumination detrending, post-wash variance normalization, and Pooled TVN."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np


@lru_cache(maxsize=16)
def _poly2d_basis_pinv(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute 2D quadratic polynomial design matrix and pseudo-inverse for meniscus detrending."""
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    basis = np.stack(
        [
            np.ones_like(yy),
            yy,
            xx,
            yy ** 2,
            yy * xx,
            xx ** 2,
        ],
        axis=-1,
    ).reshape(-1, 6)
    pinv = np.linalg.pinv(basis)
    return basis, pinv


def detrend_meniscus_shading(frames: np.ndarray) -> np.ndarray:
    """Remove smooth 2D well-edge meniscus shading and illumination gradients via polynomial fit.

    Args:
        frames: Array of shape `(..., H, W)` in `[0, 1]`.

    Returns:
        Detrended array of same shape centered around original global median intensity.
    """
    orig_shape = frames.shape
    h, w = orig_shape[-2], orig_shape[-1]
    basis, pinv = _poly2d_basis_pinv(h, w)

    flat = frames.reshape(-1, h * w)
    coeffs = flat @ pinv.T  # (N, 6)
    bg = coeffs @ basis.T  # (N, H*W)
    mean_bg = bg.mean(axis=1, keepdims=True)
    corrected = flat - bg + mean_bg
    return np.clip(corrected.reshape(orig_shape), 0.0, 1.0).astype(np.float32)


def post_wash_variance_normalize(
    frames: np.ndarray,
    washed_pre_imaging: bool = True,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply media-wash-gated normalization following Schöb et al. (2026).

    On DPBS-washed frames (debris stripped), per-frame variance normalization unlocks high
    clone-level signal; on unwashed frames containing floating debris, gentler robust centering
    avoids amplifying dark debris contrast spikes.
    """
    orig_shape = frames.shape
    h, w = orig_shape[-2], orig_shape[-1]
    flat = frames.reshape(-1, h * w).astype(np.float32)

    if washed_pre_imaging:
        mu = flat.mean(axis=1, keepdims=True)
        sigma = flat.std(axis=1, keepdims=True) + eps
        normed = (flat - mu) / sigma
        # Rescale smoothly to [0, 1] around 0.5 for compatible CNN/ViT input dynamic range
        normed = np.clip(0.5 + 0.18 * normed, 0.0, 1.0)
    else:
        # Robust median/IQR centering prevents floating debris outliers from skewing variance
        med = np.median(flat, axis=1, keepdims=True)
        q75 = np.percentile(flat, 75, axis=1, keepdims=True)
        q25 = np.percentile(flat, 25, axis=1, keepdims=True)
        iqr = np.maximum(q75 - q25, eps)
        normed = np.clip(0.5 + 0.15 * (flat - med) / iqr, 0.0, 1.0)

    return normed.reshape(orig_shape).astype(np.float32)


def preprocess_well_frames(
    frames: np.ndarray,
    washed_pre_imaging: bool = True,
    detrend_meniscus: bool = True,
    use_post_wash_variance_norm: bool = True,
) -> np.ndarray:
    """Run full physics-aware frame preprocessing on a well stack `(M_fov, T, C, H, W)`."""
    out = frames.astype(np.float32)
    if detrend_meniscus:
        out = detrend_meniscus_shading(out)
    if use_post_wash_variance_norm:
        out = post_wash_variance_normalize(out, washed_pre_imaging=washed_pre_imaging)
    return out


class PooledTVNormalizer:
    """Pooled Typical Variation Normalization (TVN) using reference control wells.

    Centers each plate/batch by its reference control wells' mean embedding and applies ZCA/PCA
    whitening fitted solely on pooled control-well residuals across batches—stripping non-affine
    plate batch shifts without leaking test-condition labels.
    """

    def __init__(self, reg_eps: float = 1e-3, max_components: int | None = None) -> None:
        self.reg_eps = reg_eps
        self.max_components = max_components
        self.global_mean_: np.ndarray | None = None
        self.batch_means_: dict[str, np.ndarray] = {}
        self.whitening_matrix_: np.ndarray | None = None

    def fit(
        self,
        embeddings: np.ndarray,
        batch_ids: Sequence[str],
        is_control_mask: Sequence[bool],
    ) -> "PooledTVNormalizer":
        """Fit TVN transform exclusively on reference control wells."""
        emb = np.asarray(embeddings, dtype=np.float64)
        ctrl_mask = np.asarray(is_control_mask, dtype=bool)
        if not np.any(ctrl_mask):
            # Fallback to global centering/whitening if a synthetic subset omits control flags
            ctrl_mask = np.ones(len(emb), dtype=bool)

        ctrl_emb = emb[ctrl_mask]
        ctrl_batches = [b for b, m in zip(batch_ids, ctrl_mask) if m]

        self.global_mean_ = ctrl_emb.mean(axis=0)
        self.batch_means_ = {}

        centered_ctrl = np.zeros_like(ctrl_emb)
        for batch in set(ctrl_batches):
            idx = np.array([b == batch for b in ctrl_batches], dtype=bool)
            b_mean = ctrl_emb[idx].mean(axis=0)
            self.batch_means_[batch] = b_mean
            centered_ctrl[idx] = ctrl_emb[idx] - b_mean

        # Compute shrinkage-regularized ZCA whitening on pooled control residuals
        # Prevents nullspace noise blow-up when control wells N_ctrl < embedding dim D
        n_samples = max(len(centered_ctrl) - 1, 1)
        cov = (centered_ctrl.T @ centered_ctrl) / n_samples
        dim = cov.shape[0]
        mean_var = max(float(np.trace(cov)) / max(dim, 1), self.reg_eps)
        shrinkage = min(0.65, dim / max(dim + len(ctrl_emb), 1))
        cov_reg = (1.0 - shrinkage) * cov + (shrinkage * mean_var + self.reg_eps) * np.eye(dim)

        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        idx_desc = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx_desc], self.reg_eps)
        eigvecs = eigvecs[:, idx_desc]

        if self.max_components is not None:
            k = min(self.max_components, eigvecs.shape[1])
            eigvals = eigvals[:k]
            eigvecs = eigvecs[:, :k]

        inv_sqrt = 1.0 / np.sqrt(eigvals)
        self.whitening_matrix_ = (eigvecs * inv_sqrt) @ eigvecs.T
        return self

    def transform(self, embeddings: np.ndarray, batch_ids: Sequence[str]) -> np.ndarray:
        """Apply plate-control centering and pooled control whitening."""
        if self.global_mean_ is None or self.whitening_matrix_ is None:
            raise RuntimeError("PooledTVNormalizer must be fitted before calling transform().")

        emb = np.asarray(embeddings, dtype=np.float64)
        out = np.empty_like(emb)
        for i, batch in enumerate(batch_ids):
            ref_mean = self.batch_means_.get(batch, self.global_mean_)
            out[i] = (emb[i] - ref_mean) @ self.whitening_matrix_
        return out.astype(np.float32)

    def fit_transform(
        self,
        embeddings: np.ndarray,
        batch_ids: Sequence[str],
        is_control_mask: Sequence[bool],
    ) -> np.ndarray:
        return self.fit(embeddings, batch_ids, is_control_mask).transform(embeddings, batch_ids)
