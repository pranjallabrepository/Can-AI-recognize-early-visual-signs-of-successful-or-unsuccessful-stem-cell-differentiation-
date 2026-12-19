"""2D Fourier Structure Factor S(q) analysis and confluence/spectral baselines.

Guards against wet-lab & density shortcuts (Pitfall #2):
  - Computes radial 2D FFT Structure Factor S(q) to verify ~20 um cellular architecture peaks
  - Provides a simple confluence + 2D-FFT Random Forest / Logistic baseline to ensure
    deep spatiotemporal models genuinely outperform density shortcuts (Hojo et al. 2025; Schöb et al. 2026).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ipsc_mda_vision.data.dataset import WellSample


def compute_fourier_structure_factor(
    images: np.ndarray,
    pixel_size_um: float = 1.24,
    num_radial_bins: int = 24,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute azimuthally averaged 2D Fourier Structure Factor S(q).

    Args:
        images: Array of shape `(..., H, W)` in `[0, 1]`.
        pixel_size_um: Physical pixel spacing in micrometers.
        num_radial_bins: Number of radial frequency bins.

    Returns:
        `q_centers_inv_um`: Spatial frequency bin centers in `um^-1`.
        `s_q`: Mean normalized radial power S(q).
        `dominant_spacing_um`: Characteristic spatial wavelength `1 / q_peak` (excluding DC).
    """
    h, w = images.shape[-2], images.shape[-1]
    flat = images.reshape(-1, h, w).astype(np.float64)

    # Subtract per-frame mean (suppress DC spike) and apply Hann window to avoid boundary ringing
    win_y = np.hanning(h)[:, None]
    win_x = np.hanning(w)[None, :]
    window = win_y * win_x
    centered = (flat - flat.mean(axis=(1, 2), keepdims=True)) * window

    fft2 = np.fft.fftshift(np.fft.fft2(centered, axes=(1, 2)), axes=(1, 2))
    power = (np.abs(fft2) ** 2).mean(axis=0) / max(h * w, 1)

    fy = np.fft.fftshift(np.fft.fftfreq(h, d=pixel_size_um))
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=pixel_size_um))
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    q_grid = np.sqrt(fyy ** 2 + fxx ** 2)

    q_min = 1.0 / (min(h, w) * pixel_size_um * 0.5)
    q_max = 0.5 / pixel_size_um
    edges = np.linspace(q_min, q_max, num_radial_bins + 1)
    q_centers = 0.5 * (edges[:-1] + edges[1:])

    s_q = np.zeros(num_radial_bins, dtype=np.float64)
    for b in range(num_radial_bins):
        mask = (q_grid >= edges[b]) & (q_grid < edges[b + 1])
        if np.any(mask):
            s_q[b] = power[mask].mean()

    total = s_q.sum()
    if total > 0:
        s_q = s_q / total

    # Ignore the lowest 2 coarse illumination bins when identifying cellular spacing peak
    search_start = min(2, max(0, num_radial_bins - 1))
    peak_idx = search_start + int(np.argmax(s_q[search_start:]))
    dominant_spacing_um = float(1.0 / max(q_centers[peak_idx], 1e-6))
    return q_centers.astype(np.float32), s_q.astype(np.float32), dominant_spacing_um


def extract_well_spectral_features(
    sample: WellSample,
    pixel_size_um: float = 1.24,
    num_radial_bins: int = 24,
) -> np.ndarray:
    """Extract interpretable confluence, intensity variance, and 2D FFT S(q) baseline features."""
    frames = sample.frames[:, :, 0]  # (M_fov, T, H, W)
    # Estimate foreground cellular occupancy relative to local background quantiles
    bg_est = np.percentile(frames, 75, axis=(-2, -1), keepdims=True)
    foreground = (np.abs(frames - bg_est) > 0.06).mean(axis=(-2, -1))  # (M_fov, T)

    mean_conf_t = foreground.mean(axis=0)  # (T,)
    conf_initial = float(mean_conf_t[0])
    conf_final = float(mean_conf_t[-1])
    conf_slope = float(conf_final - conf_initial)
    frame_var_mean = float(frames.var(axis=(-2, -1)).mean())
    frame_var_delta = float(frames[:, -1].var() - frames[:, 0].var())

    # Early vs late radial S(q)
    _, sq_early, peak_early = compute_fourier_structure_factor(frames[:, : max(1, frames.shape[1] // 2)], pixel_size_um, num_radial_bins)
    _, sq_late, peak_late = compute_fourier_structure_factor(frames[:, max(1, frames.shape[1] // 2) :], pixel_size_um, num_radial_bins)

    return np.concatenate(
        [
            np.array([conf_initial, conf_final, conf_slope, frame_var_mean, frame_var_delta, peak_early, peak_late], dtype=np.float32),
            sq_early,
            sq_late,
        ]
    )


class ConfluenceSpectralBaseline:
    """Interpretable confluence + 2D-FFT spectral baseline (Hojo et al. 2025 / Pitfall #2 check)."""

    def __init__(self, pixel_size_um: float = 1.24, num_radial_bins: int = 24) -> None:
        self.pixel_size_um = pixel_size_um
        self.num_radial_bins = num_radial_bins
        self.tier1_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        self.tier2_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))

    def _featurize(self, samples: Sequence[WellSample]) -> np.ndarray:
        return np.stack(
            [extract_well_spectral_features(s, self.pixel_size_um, self.num_radial_bins) for s in samples],
            axis=0,
        )

    def fit(self, samples: Sequence[WellSample]) -> "ConfluenceSpectralBaseline":
        x = self._featurize(samples)
        y1 = np.array([s.tier1_competent for s in samples], dtype=int)
        y2 = np.array([s.tier2_wnt_regime for s in samples], dtype=int)
        self.tier1_clf.fit(x, y1)
        self.tier2_clf.fit(x, y2)
        return self

    def predict_proba(self, samples: Sequence[WellSample]) -> tuple[np.ndarray, np.ndarray]:
        x = self._featurize(samples)
        p_t1 = self.tier1_clf.predict_proba(x)[:, 1]
        p_t2 = self.tier2_clf.predict_proba(x)
        return p_t1, p_t2
