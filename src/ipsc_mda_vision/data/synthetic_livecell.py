"""Biophysically grounded live-cell synthetic time-lapse cohort generator.

Simulates multi-donor, multi-clone, multi-plate human iPSC-to-mDA differentiation videos
(Days 0-12) including realistic experimental confounders documented in the proposal:
  - ~25% intrinsic donor/line neuralization failure (Jerber et al. 2021)
  - Razor-thin CHIR99021 WNT cliff (under-caudalized STN drift vs. optimal floor-plate vs. over-caudalized)
  - Donor morphological fingerprints (baseline colony eccentricity / size bias)
  - Plate-level non-affine batch effects (meniscus shading, gamma shift, illumination tilt)
  - DPBS washing variance shift (floating debris on unwashed plates)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipsc_mda_vision.data.dataset import WellSample


@dataclass
class SyntheticCohortConfig:
    num_donors: int = 6
    clones_per_donor: int = 2
    batches_per_clone: int = 2
    wells_per_batch_group: int = 2
    fovs_per_well: int = 4
    num_frames: int = 8
    height: int = 64
    width: int = 64
    pixel_size_um: float = 1.24
    aux_dim: int = 8
    seed: int = 42


def _make_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    return np.meshgrid(y, x, indexing="ij")


def _render_fov_sequence(
    rng: np.random.Generator,
    yy: np.ndarray,
    xx: np.ndarray,
    num_frames: int,
    pixel_size_um: float,
    tier1_competent: int,
    tier2_regime: int,
    tier3_en1: float,
    donor_aspect: float,
    batch_gamma: float,
    batch_offset: float,
    meniscus_strength: float,
    washed_pre_imaging: bool,
) -> np.ndarray:
    """Render a realistic 2D+time (T, 1, H, W) live-cell microscopy sequence."""
    h, w = yy.shape
    frames = np.zeros((num_frames, 1, h, w), dtype=np.float32)

    # Spatial cellular frequency calibrated so ~20 um cell spacing yields an authentic S(q) peak
    cell_spacing_px = 20.0 / max(pixel_size_um, 0.25)
    freq_base = 2.0 * np.pi / max(cell_spacing_px, 4.0)

    # Initial colony centers in this FOV
    num_colonies = int(rng.integers(3, 6))
    centers_y = rng.uniform(-0.55, 0.55, size=num_colonies)
    centers_x = rng.uniform(-0.55, 0.55, size=num_colonies)
    base_radii = rng.uniform(0.14, 0.24, size=num_colonies)
    phase_offsets = rng.uniform(0, 2 * np.pi, size=num_colonies)

    # Grid coordinates in pixel units for cellular packing texture
    py = (yy + 1.0) * 0.5 * h
    px = (xx + 1.0) * 0.5 * w

    # Non-biological plate meniscus shading (stronger toward FOV/well perimeter)
    radial_dist2 = yy ** 2 + xx ** 2
    meniscus = meniscus_strength * radial_dist2 + 0.03 * xx

    # Unwashed debris positions
    n_debris = 0 if washed_pre_imaging else int(rng.integers(8, 16))
    debris_y = rng.uniform(-0.9, 0.9, size=n_debris)
    debris_x = rng.uniform(-0.9, 0.9, size=n_debris)

    for t in range(num_frames):
        tau = t / max(num_frames - 1, 1)

        if tier1_competent == 1:
            # Competent colony: rapid F-actin flattening (area expands, sharp boundary, smooth dome)
            expansion = 1.0 + 0.95 * tau
            if tier2_regime == 2:  # Over-caudalized hyper-proliferative
                expansion = 1.0 + 1.35 * tau
            elif tier2_regime == 0:  # Under-caudalized slower expansion
                expansion = 1.0 + 0.55 * tau
        else:
            # Failing line: colony contraction/fragmentation after Day 2
            expansion = 1.0 + 0.15 * tau - 0.35 * (tau ** 2)

        colony_mask = np.zeros((h, w), dtype=np.float32)
        interior_texture = np.zeros((h, w), dtype=np.float32)

        for idx in range(num_colonies):
            dy = (yy - centers_y[idx]) * donor_aspect
            dx = (xx - centers_x[idx]) / donor_aspect
            r = np.sqrt(dy ** 2 + dx ** 2)
            rad = max(0.05, base_radii[idx] * expansion)

            if tier1_competent == 1:
                # Sharp phase-contrast colony rim + flattening interior
                edge_sharpness = 26.0 if tier2_regime == 1 else 18.0
                mask = 1.0 / (1.0 + np.exp(edge_sharpness * (r - rad)))
                rim = np.exp(-((r - rad) ** 2) / (2 * 0.025 ** 2))
                colony_mask = np.maximum(colony_mask, mask + 0.25 * rim)

                if tier2_regime == 1:
                    # Flat floor-plate epithelial packing (~20 um periodicity)
                    lattice = (
                        np.sin(freq_base * px + phase_offsets[idx] + 0.4 * tau)
                        * np.cos(freq_base * py - 0.3 * tau)
                    )
                    # Subtle caudal EN1+ compaction cue
                    compaction = 0.08 + 0.06 * tier3_en1
                    interior_texture += mask * compaction * lattice
                elif tier2_regime == 0:
                    # Dorsal / rostral radial rosette rings + interkinetic nuclear oscillation
                    rosette = np.sin(18.0 * r - 2.8 * tau + phase_offsets[idx])
                    interior_texture += mask * 0.14 * rosette
                else:
                    # Over-caudalized swirling/elongated high-frequency drift
                    swirl = np.sin(1.4 * freq_base * (px + 0.4 * py) + 1.1 * tau + phase_offsets[idx])
                    interior_texture += mask * 0.13 * swirl
            else:
                # Failing line: disintegrating cluster with noisy voids
                broken_rad = rad * (0.8 + 0.25 * np.sin(6.0 * np.arctan2(dy, dx)))
                mask = 1.0 / (1.0 + np.exp(10.0 * (r - broken_rad)))
                colony_mask = np.maximum(colony_mask, 0.75 * mask)
                interior_texture += mask * rng.normal(0.0, 0.09, size=(h, w)).astype(np.float32)

        colony_mask = np.clip(colony_mask, 0.0, 1.2)
        bg = 0.48 + meniscus

        # Competent colonies flatten (central optical density drops smoothly over time)
        colony_contrast = (0.20 - 0.07 * tau) if tier1_competent == 1 else (0.14 - 0.04 * tau)
        img = bg - colony_contrast * np.clip(colony_mask, 0.0, 1.0) + interior_texture

        # Floating debris on unwashed wells (drifts across frames, inflates patch variance)
        for dy_d, dx_d in zip(debris_y, debris_x):
            drift_y = dy_d + 0.08 * tau * rng.normal()
            drift_x = dx_d + 0.08 * tau * rng.normal()
            spot = np.exp(-(((yy - drift_y) ** 2 + (xx - drift_x) ** 2) / (2 * 0.025 ** 2)))
            img -= 0.28 * spot

        # Non-affine batch gamma + offset + sensor shot noise
        img = np.clip(img, 0.02, 0.98)
        img = (img ** batch_gamma) + batch_offset + rng.normal(0.0, 0.018, size=(h, w))
        frames[t, 0] = np.clip(img, 0.0, 1.0).astype(np.float32)

    return frames


def generate_synthetic_cohort(cfg: SyntheticCohortConfig | None = None) -> list[WellSample]:
    """Generate a hierarchical multi-donor, multi-clone, multi-batch cohort of WellSamples."""
    cfg = cfg or SyntheticCohortConfig()
    rng = np.random.default_rng(cfg.seed)
    yy, xx = _make_grid(cfg.height, cfg.width)

    samples: list[WellSample] = []

    # Donor intrinsic competence (~25% failed lines across donors, Jerber et al.)
    donor_pass_prob = np.linspace(0.25, 0.95, cfg.num_donors)
    rng.shuffle(donor_pass_prob)

    # Plate/batch non-affine optical parameters
    total_batches = cfg.batches_per_clone
    batch_params = {
        f"B{b}": {
            "gamma": float(rng.uniform(0.85, 1.18)),
            "offset": float(rng.uniform(-0.05, 0.05)),
            "meniscus": float(rng.uniform(0.04, 0.14)),
            "washed": bool(b % 2 == 0),
        }
        for b in range(total_batches)
    }

    well_idx = 0
    for d in range(cfg.num_donors):
        donor_id = f"D{d:02d}"
        donor_aspect = float(rng.uniform(0.86, 1.16))
        donor_fail_bias = donor_pass_prob[d]

        for c in range(cfg.clones_per_donor):
            clone_id = f"{donor_id}_C{c}"

            for b in range(total_batches):
                batch_id = f"B{b}"
                bp = batch_params[batch_id]

                for w_rep in range(cfg.wells_per_batch_group):
                    # Ensure at least one reference control well per (donor_batch / batch)
                    is_control = (d == 0 and c == 0 and w_rep == 0) or (c == 0 and w_rep == 0 and d % 2 == 0)

                    if is_control:
                        tier1 = 1
                        tier2 = 1
                        chir_dose = 3.0
                    else:
                        tier1 = int(rng.random() < donor_fail_bias)
                        if tier1 == 0:
                            tier2 = int(rng.choice([0, 2]))
                            chir_dose = float(rng.choice([0.7, 9.0]))
                        else:
                            tier2 = int(rng.choice([0, 1, 2], p=[0.25, 0.50, 0.25]))
                            if tier2 == 0:
                                chir_dose = float(rng.uniform(0.5, 1.0))
                            elif tier2 == 1:
                                chir_dose = float(rng.uniform(2.8, 7.5))
                            else:
                                chir_dose = float(rng.uniform(8.2, 10.5))

                    # Day 16 EN1+/APCDD1+ caudal purity & Day 40-60 A9 yield
                    if tier1 == 0:
                        en1_apcdd1 = float(np.clip(rng.normal(0.08, 0.04), 0.01, 0.25))
                        a9_yield = float(np.clip(rng.normal(0.04, 0.02), 0.0, 0.12))
                    elif tier2 == 1:
                        en1_apcdd1 = float(np.clip(rng.normal(0.78, 0.09), 0.45, 0.96))
                        a9_yield = float(np.clip(0.65 * en1_apcdd1 + rng.normal(0.10, 0.06), 0.25, 0.88))
                    elif tier2 == 0:
                        # Rostral STN mimic: FOXA2+/LMX1A+ high, but EN1+/APCDD1+ low!
                        en1_apcdd1 = float(np.clip(rng.normal(0.22, 0.07), 0.05, 0.42))
                        a9_yield = float(np.clip(rng.normal(0.14, 0.05), 0.02, 0.30))
                    else:
                        en1_apcdd1 = float(np.clip(rng.normal(0.30, 0.08), 0.10, 0.50))
                        a9_yield = float(np.clip(rng.normal(0.18, 0.06), 0.03, 0.35))

                    fov_list = [
                        _render_fov_sequence(
                            rng=rng,
                            yy=yy,
                            xx=xx,
                            num_frames=cfg.num_frames,
                            pixel_size_um=cfg.pixel_size_um,
                            tier1_competent=tier1,
                            tier2_regime=tier2,
                            tier3_en1=en1_apcdd1,
                            donor_aspect=donor_aspect,
                            batch_gamma=bp["gamma"],
                            batch_offset=bp["offset"],
                            meniscus_strength=bp["meniscus"],
                            washed_pre_imaging=bp["washed"],
                        )
                        for _ in range(cfg.fovs_per_well)
                    ]
                    frames = np.stack(fov_list, axis=0)  # (M_fov, T, 1, H, W)

                    # Sparse spent-media / Day 11 APCDD1+EN1 anchor vector for multimodal fusion
                    aux = rng.normal(0.0, 0.15, size=(cfg.aux_dim,)).astype(np.float32)
                    aux[0] += 1.6 * en1_apcdd1
                    aux[1] += 1.4 * a9_yield
                    aux[2] += 0.9 if tier2 == 1 else -0.6

                    # R&D-only genetic reporter (PITX3-GFP) trajectory for distillation
                    t_axis = np.linspace(0.0, 1.0, cfg.num_frames, dtype=np.float32)
                    reporter = np.clip(en1_apcdd1 * (t_axis ** 1.5), 0.0, 1.0).astype(np.float32)

                    samples.append(
                        WellSample(
                            well_id=f"W{well_idx:04d}",
                            donor_id=donor_id,
                            clone_id=clone_id,
                            batch_id=batch_id,
                            frames=frames,
                            tier1_competent=tier1,
                            tier2_wnt_regime=tier2,
                            tier3_en1_apcdd1=en1_apcdd1,
                            tier3_a9_yield=a9_yield,
                            is_control_well=is_control,
                            washed_pre_imaging=bp["washed"],
                            chir_dose_um=chir_dose,
                            aux_anchors=aux,
                            reporter_trajectory=reporter,
                        )
                    )
                    well_idx += 1

    return samples
