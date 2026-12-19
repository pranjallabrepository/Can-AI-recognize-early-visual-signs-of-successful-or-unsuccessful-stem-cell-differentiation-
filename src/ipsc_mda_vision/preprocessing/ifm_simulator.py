"""Phase-contrast & meniscus Image Formation Model (IFM) physics simulator.

Implements differentiable optical perturbations specific to in-incubator brightfield and
phase-contrast microscopy (ringing phase halos via Difference-of-Gaussians PSF, 96-well
radial meniscus illumination gradients, non-affine detector gamma curves, and defocus blur)
for IFM physics-simulated LoRA fine-tuning.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel2d(kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    return torch.outer(g1d, g1d)


class PhaseContrastIFMAugmentor(nn.Module):
    """Differentiable phase-contrast Image Formation Model (IFM) domain-shift simulator."""

    def __init__(
        self,
        halo_strength_range: tuple[float, float] = (0.0, 0.35),
        meniscus_range: tuple[float, float] = (-0.08, 0.12),
        gamma_range: tuple[float, float] = (0.82, 1.22),
        noise_std_range: tuple[float, float] = (0.005, 0.03),
        defocus_prob: float = 0.4,
    ) -> None:
        super().__init__()
        self.halo_strength_range = halo_strength_range
        self.meniscus_range = meniscus_range
        self.gamma_range = gamma_range
        self.noise_std_range = noise_std_range
        self.defocus_prob = defocus_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply randomized phase-contrast optical shifts to input video tensor.

        Args:
            x: Tensor of shape `(..., C, H, W)` in `[0, 1]`.
        """
        orig_shape = x.shape
        c, h, w = orig_shape[-3], orig_shape[-2], orig_shape[-1]
        flat = x.reshape(-1, c, h, w).clamp(1e-4, 1.0 - 1e-4)
        batch_n = flat.shape[0]
        device, dtype = flat.device, flat.dtype

        # 1. Phase-contrast halo artifact (Difference-of-Gaussians spatial ringing)
        k_inner = _gaussian_kernel2d(5, 0.85, device, dtype)
        k_outer = _gaussian_kernel2d(9, 2.2, device, dtype)
        k_outer_padded = F.pad(k_inner, (2, 2, 2, 2)) - k_outer
        dog_kernel = k_outer_padded.view(1, 1, 9, 9).repeat(c, 1, 1, 1)
        halo_map = F.conv2d(flat, dog_kernel, padding=4, groups=c)
        halo_w = torch.empty((batch_n, 1, 1, 1), device=device, dtype=dtype).uniform_(
            *self.halo_strength_range
        )
        out = flat + halo_w * halo_map

        # 2. Optional mild optical defocus (Z-drift inside incubator)
        if torch.rand(1, device=device).item() < self.defocus_prob:
            blur_k = _gaussian_kernel2d(5, 1.1, device, dtype).view(1, 1, 5, 5).repeat(c, 1, 1, 1)
            out = F.conv2d(out, blur_k, padding=2, groups=c)

        # 3. Non-affine detector gamma shift (that linear tile normalization cannot invert)
        gamma = torch.empty((batch_n, 1, 1, 1), device=device, dtype=dtype).uniform_(*self.gamma_range)
        out = out.clamp(1e-4, 1.0) ** gamma

        # 4. 96-well edge meniscus illumination shading + linear tilt
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        r2 = (grid_y ** 2 + grid_x ** 2).view(1, 1, h, w)
        men_w = torch.empty((batch_n, 1, 1, 1), device=device, dtype=dtype).uniform_(*self.meniscus_range)
        tilt_w = torch.empty((batch_n, 1, 1, 1), device=device, dtype=dtype).uniform_(-0.04, 0.04)
        out = out + men_w * r2 + tilt_w * grid_x.view(1, 1, h, w)

        # 5. Sensor shot/read noise
        noise_std = torch.empty((batch_n, 1, 1, 1), device=device, dtype=dtype).uniform_(
            *self.noise_std_range
        )
        out = out + torch.randn_like(out) * noise_std
        return out.clamp(0.0, 1.0).reshape(orig_shape)
