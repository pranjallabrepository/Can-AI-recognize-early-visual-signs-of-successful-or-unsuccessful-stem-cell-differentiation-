"""Tests for physics-aware preprocessing, IFM simulation, LODO/LOBO splits, RTG, and Grad-CAM."""

import numpy as np
import pytest
import torch

from ipsc_mda_vision.data import SyntheticCohortConfig, generate_synthetic_cohort
from ipsc_mda_vision.evaluation import (
    LeaveOneBatchOutSplitter,
    LeaveOneDonorOutSplitter,
    assert_no_hierarchical_leakage,
    audit_cellular_attribution,
    compute_rank_to_group_score,
    compute_spatiotemporal_gradcam,
)
from ipsc_mda_vision.models import DopaminergicTrajectoryNet
from ipsc_mda_vision.preprocessing import (
    PhaseContrastIFMAugmentor,
    PooledTVNormalizer,
    compute_fourier_structure_factor,
    detrend_meniscus_shading,
    post_wash_variance_normalize,
)


def test_meniscus_detrending_and_wash_norm() -> None:
    y = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    meniscus = 0.5 + 0.15 * (yy ** 2 + xx ** 2) + 0.04 * xx
    detrended = detrend_meniscus_shading(meniscus[None, None, :, :])
    assert detrended.std() < 1e-4

    washed = post_wash_variance_normalize(np.random.rand(2, 4, 1, 64, 64).astype(np.float32), True)
    unwashed = post_wash_variance_normalize(np.random.rand(2, 4, 1, 64, 64).astype(np.float32), False)
    assert 0.0 <= washed.min() <= washed.max() <= 1.0
    assert 0.0 <= unwashed.min() <= unwashed.max() <= 1.0


def test_pooled_tvn_removes_plate_shift() -> None:
    rng = np.random.default_rng(7)
    bio = rng.normal(0.0, 1.0, size=(24, 16))
    batches = ["B0"] * 12 + ["B1"] * 12
    is_ctrl = [i % 3 == 0 for i in range(24)]
    shifted = bio.copy()
    shifted[12:] += 5.0  # Strong non-zero plate offset on B1

    tvn = PooledTVNormalizer().fit(shifted, batches, is_ctrl)
    corrected = tvn.transform(shifted, batches)
    mean_gap_raw = np.linalg.norm(shifted[:12].mean(axis=0) - shifted[12:].mean(axis=0))
    mean_gap_tvn = np.linalg.norm(corrected[:12].mean(axis=0) - corrected[12:].mean(axis=0))
    assert mean_gap_tvn < mean_gap_raw * 0.25


def test_ifm_augmentor_and_fourier_spacing() -> None:
    ifm = PhaseContrastIFMAugmentor()
    x = torch.rand(2, 4, 1, 64, 64, requires_grad=True)
    y = ifm(x)
    assert y.shape == x.shape
    assert 0.0 <= float(y.detach().min()) <= float(y.detach().max()) <= 1.0
    y.mean().backward()
    assert x.grad is not None

    # Create a 20 um periodic lattice at 1.24 um/px (~16.1 px period)
    px_um = 1.24
    period_px = 20.0 / px_um
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    pattern = 0.5 + 0.2 * np.sin(2 * np.pi * xx / period_px) * np.cos(2 * np.pi * yy / period_px)
    _, s_q, dominant_um = compute_fourier_structure_factor(pattern[None, :, :], pixel_size_um=px_um)
    assert np.isclose(s_q.sum(), 1.0, atol=1e-4)
    assert 10.0 <= dominant_um <= 30.0


def test_lodo_lobo_splits_and_leakage_assertion() -> None:
    cohort = generate_synthetic_cohort(
        SyntheticCohortConfig(num_donors=3, clones_per_donor=2, batches_per_clone=2, wells_per_batch_group=1)
    )
    for _, train_s, test_s in LeaveOneDonorOutSplitter().split(cohort):
        assert_no_hierarchical_leakage(train_s, test_s, strategy="lodo")
    for _, train_s, test_s in LeaveOneBatchOutSplitter().split(cohort):
        assert_no_hierarchical_leakage(train_s, test_s, strategy="lobo")

    # Intentionally leak a donor across train and test -> must raise AssertionError
    with pytest.raises(AssertionError):
        assert_no_hierarchical_leakage(cohort[:-1], [cohort[0]], strategy="lodo")


def test_rtg_confounder_and_gradcam_audit() -> None:
    rng = np.random.default_rng(11)
    donors = ["D0"] * 8 + ["D1"] * 8 + ["D2"] * 8
    # Donor-memorizing embeddings
    clustered = np.vstack(
        [
            rng.normal([5.0, 0.0, 0.0, 0.0], 0.1, size=(8, 4)),
            rng.normal([0.0, 5.0, 0.0, 0.0], 0.1, size=(8, 4)),
            rng.normal([0.0, 0.0, 5.0, 0.0], 0.1, size=(8, 4)),
        ]
    )
    mixed = rng.normal(0.0, 1.0, size=(24, 4))
    rtg_leaky = compute_rank_to_group_score(clustered, donors)
    rtg_clean = compute_rank_to_group_score(mixed, donors)
    assert rtg_leaky["rtg_mean"] < 0.25
    assert rtg_leaky["nn1_group_match"] > 0.9
    assert rtg_clean["rtg_mean"] > 0.35

    model = DopaminergicTrajectoryNet(encoder_type="r2plus1d", num_frames=4, embed_dim=32, mil_hidden_dim=16)
    frames = torch.rand(1, 2, 4, 1, 32, 32)
    cam = compute_spatiotemporal_gradcam(model, frames, target="tier1")
    assert cam.shape == (1, 2, 4, 32, 32)
    audit = audit_cellular_attribution(frames.numpy(), cam, pixel_size_um=1.24)
    assert 0.0 <= audit["foreground_attribution_ratio"] <= 1.0
    assert audit["dominant_fourier_spacing_um"] > 0.0
