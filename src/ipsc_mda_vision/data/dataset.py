"""PyTorch dataset and manifest loader for multi-FOV well-level live-cell trajectories."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class WellSample:
    """Single well trajectory paired with hierarchical donor/clone/batch metadata and multi-tier targets."""

    well_id: str
    donor_id: str
    clone_id: str
    batch_id: str
    frames: np.ndarray  # Shape: (M_fov, T, C, H, W), float32 in [0, 1]
    tier1_competent: int
    tier2_wnt_regime: int  # 0=under-caudalized, 1=optimal, 2=over-caudalized
    tier3_en1_apcdd1: float
    tier3_a9_yield: float
    is_control_well: bool = False
    washed_pre_imaging: bool = True
    chir_dose_um: float = 3.0
    aux_anchors: np.ndarray | None = None  # Shape: (aux_dim,)
    reporter_trajectory: np.ndarray | None = None  # Shape: (T,), R&D-only PITX3/TH signal


class WellTrajectoryDataset(Dataset):
    """Dataset returning multi-FOV spatiotemporal bags and multi-tier differentiation targets."""

    def __init__(
        self,
        samples: list[WellSample],
        transform: Callable[[np.ndarray, WellSample], np.ndarray] | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | bool]:
        sample = self.samples[idx]
        frames = sample.frames.astype(np.float32)
        if self.transform is not None:
            frames = self.transform(frames, sample).astype(np.float32)

        aux = (
            sample.aux_anchors.astype(np.float32)
            if sample.aux_anchors is not None
            else np.zeros((8,), dtype=np.float32)
        )
        reporter = (
            sample.reporter_trajectory.astype(np.float32)
            if sample.reporter_trajectory is not None
            else np.full((frames.shape[1],), np.nan, dtype=np.float32)
        )

        return {
            "frames": torch.from_numpy(frames),  # (M_fov, T, C, H, W)
            "aux_anchors": torch.from_numpy(aux),
            "reporter_trajectory": torch.from_numpy(reporter),
            "tier1_competent": torch.tensor(sample.tier1_competent, dtype=torch.float32),
            "tier2_wnt_regime": torch.tensor(sample.tier2_wnt_regime, dtype=torch.long),
            "tier3_en1_apcdd1": torch.tensor(sample.tier3_en1_apcdd1, dtype=torch.float32),
            "tier3_a9_yield": torch.tensor(sample.tier3_a9_yield, dtype=torch.float32),
            "well_id": sample.well_id,
            "donor_id": sample.donor_id,
            "clone_id": sample.clone_id,
            "batch_id": sample.batch_id,
            "is_control_well": sample.is_control_well,
            "washed_pre_imaging": sample.washed_pre_imaging,
        }


def collate_well_batch(batch: list[dict]) -> dict:
    """Collate well dictionaries into batched tensors while preserving string metadata lists."""
    out: dict = {}
    tensor_keys = [
        "frames",
        "aux_anchors",
        "reporter_trajectory",
        "tier1_competent",
        "tier2_wnt_regime",
        "tier3_en1_apcdd1",
        "tier3_a9_yield",
    ]
    for key in tensor_keys:
        out[key] = torch.stack([item[key] for item in batch], dim=0)
    for meta_key in ["well_id", "donor_id", "clone_id", "batch_id", "is_control_well", "washed_pre_imaging"]:
        out[meta_key] = [item[meta_key] for item in batch]
    return out


def _load_fov_stack(path: Path, image_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load a FOV time-lapse stack from `.npy`, `.npz`, or directory of image frames."""
    if path.suffix == ".npy":
        arr = np.load(path).astype(np.float32)
    elif path.suffix == ".npz":
        npz = np.load(path)
        arr = npz[list(npz.files)[0]].astype(np.float32)
    elif path.is_dir():
        frame_paths = sorted(
            p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        )
        if not frame_paths:
            raise ValueError(f"No image frames found in {path}")
        frames = []
        for fp in frame_paths:
            img = Image.open(fp).convert("L")
            if image_size is not None:
                img = img.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
            frames.append(np.asarray(img, dtype=np.float32) / 255.0)
        arr = np.stack(frames, axis=0)[:, None, :, :]  # (T, 1, H, W)
    else:
        raise ValueError(f"Unsupported FOV stack path: {path}")

    if arr.ndim == 3:
        arr = arr[:, None, :, :]  # (T, 1, H, W)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def load_manifest_samples(
    manifest_csv: str | Path,
    image_size: tuple[int, int] | None = None,
) -> list[WellSample]:
    """Load real experimental well trajectories from a CSV manifest.

    Required CSV columns:
      well_id, donor_id, clone_id, batch_id, fov_paths (semicolon-separated paths),
      tier1_competent, tier2_wnt_regime, tier3_en1_apcdd1, tier3_a9_yield
    Optional columns:
      is_control_well, washed_pre_imaging, chir_dose_um, aux_anchors (comma-separated floats)
    """
    manifest_path = Path(manifest_csv)
    base_dir = manifest_path.parent
    samples: list[WellSample] = []

    with manifest_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            fov_strs = [s.strip() for s in row["fov_paths"].split(";") if s.strip()]
            fov_arrays = []
            for rel_or_abs in fov_strs:
                p = Path(rel_or_abs)
                if not p.is_absolute():
                    p = base_dir / p
                fov_arrays.append(_load_fov_stack(p, image_size=image_size))
            frames = np.stack(fov_arrays, axis=0).astype(np.float32)  # (M_fov, T, C, H, W)

            aux = None
            if row.get("aux_anchors"):
                aux = np.array([float(x) for x in row["aux_anchors"].split(",")], dtype=np.float32)

            samples.append(
                WellSample(
                    well_id=row["well_id"],
                    donor_id=row["donor_id"],
                    clone_id=row["clone_id"],
                    batch_id=row["batch_id"],
                    frames=frames,
                    tier1_competent=int(row["tier1_competent"]),
                    tier2_wnt_regime=int(row["tier2_wnt_regime"]),
                    tier3_en1_apcdd1=float(row["tier3_en1_apcdd1"]),
                    tier3_a9_yield=float(row["tier3_a9_yield"]),
                    is_control_well=row.get("is_control_well", "false").lower() == "true",
                    washed_pre_imaging=row.get("washed_pre_imaging", "true").lower() == "true",
                    chir_dose_um=float(row.get("chir_dose_um", "3.0")),
                    aux_anchors=aux,
                )
            )
    return samples
