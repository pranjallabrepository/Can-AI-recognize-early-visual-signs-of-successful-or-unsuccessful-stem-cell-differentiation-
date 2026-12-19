"""End-to-end integration tests for CLI/pipeline runner and real CSV manifest loading."""

import csv
from pathlib import Path

import numpy as np

from ipsc_mda_vision.config import PipelineConfig
from ipsc_mda_vision.data import SyntheticCohortConfig, load_manifest_samples
from ipsc_mda_vision.pipeline import run_pipeline


def test_manifest_loader_roundtrip(tmp_path: Path) -> None:
    fov0 = tmp_path / "fov0.npy"
    fov1 = tmp_path / "fov1.npy"
    np.save(fov0, np.random.rand(4, 1, 32, 32).astype(np.float32))
    np.save(fov1, np.random.rand(4, 1, 32, 32).astype(np.float32))

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "well_id",
                "donor_id",
                "clone_id",
                "batch_id",
                "fov_paths",
                "tier1_competent",
                "tier2_wnt_regime",
                "tier3_en1_apcdd1",
                "tier3_a9_yield",
                "is_control_well",
                "washed_pre_imaging",
                "chir_dose_um",
                "aux_anchors",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "well_id": "W001",
                "donor_id": "D01",
                "clone_id": "D01_C0",
                "batch_id": "B0",
                "fov_paths": "fov0.npy;fov1.npy",
                "tier1_competent": "1",
                "tier2_wnt_regime": "1",
                "tier3_en1_apcdd1": "0.82",
                "tier3_a9_yield": "0.61",
                "is_control_well": "true",
                "washed_pre_imaging": "true",
                "chir_dose_um": "3.0",
                "aux_anchors": "0.8,0.6,0.1,0.0,0.0,0.0,0.0,0.0",
            }
        )

    loaded = load_manifest_samples(manifest)
    assert len(loaded) == 1
    assert loaded[0].frames.shape == (2, 4, 1, 32, 32)
    assert loaded[0].is_control_well is True
    assert loaded[0].aux_anchors is not None and loaded[0].aux_anchors.shape == (8,)


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.experiment.output_dir = str(tmp_path / "run_out")
    cfg.imaging.num_frames = 4
    cfg.imaging.fovs_per_well = 2
    cfg.imaging.image_height = 32
    cfg.imaging.image_width = 32
    cfg.model.temporal_dim = 32
    cfg.model.spatial_dim = 32
    cfg.model.mil_hidden_dim = 16
    cfg.training.epochs = 2
    cfg.training.tap_pretrain_epochs = 1
    cfg.training.batch_size = 4
    cfg.training.max_folds = 1

    syn_cfg = SyntheticCohortConfig(
        num_donors=3,
        clones_per_donor=1,
        batches_per_clone=2,
        wells_per_batch_group=2,
        fovs_per_well=2,
        num_frames=4,
        height=32,
        width=32,
        seed=42,
    )

    summary = run_pipeline(
        cfg=cfg,
        pretrain_tap=True,
        compare_2d_baseline=True,
        run_closed_loop_demo=True,
        synthetic_cfg=syn_cfg,
    )
    assert summary["num_folds_evaluated"] == 1
    assert len(summary["baseline_2d_stack"]) == 1
    assert (tmp_path / "run_out" / "metrics_summary.json").exists()
    assert (tmp_path / "run_out" / "model_frozen_gmp.pt").exists()
    assert summary["closed_loop_demo"]["gmp_sample_advisory_record"]["quality_unit_review_required"] is True
