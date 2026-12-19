"""Structured configuration dataclasses and YAML loader for iPSC mDA vision pipelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class ExperimentConfig:
    name: str = "ipsc_mda_early_trajectory_v1"
    seed: int = 42
    output_dir: str = "outputs/default"


@dataclass
class ImagingConfig:
    modality: Literal["phase_contrast", "qpi", "holotomography"] = "phase_contrast"
    pixel_size_um: float = 1.24
    num_frames: int = 8
    fovs_per_well: int = 4
    image_height: int = 64
    image_width: int = 64
    in_channels: int = 1
    use_post_wash_variance_norm: bool = True
    detrend_meniscus: bool = True
    apply_ifm_augmentation: bool = True


@dataclass
class ModelConfig:
    encoder_type: Literal["r2plus1d", "vivit"] = "r2plus1d"
    spatial_dim: int = 128
    temporal_dim: int = 128
    mil_hidden_dim: int = 64
    dropout: float = 0.2
    use_ifm_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 8.0
    aux_anchor_dim: int = 8
    use_multimodal_fusion: bool = False


@dataclass
class TrainingConfig:
    epochs: int = 12
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    tap_pretrain_epochs: int = 4
    reporter_distill_weight: float = 0.25
    tier1_loss_weight: float = 1.0
    tier2_loss_weight: float = 1.0
    tier3_en1_loss_weight: float = 0.75
    tier3_a9_loss_weight: float = 0.75
    cv_strategy: Literal["lodo", "lobo"] = "lodo"
    max_folds: int = 3


@dataclass
class OperationalConfig:
    setting: Literal["rd_screen", "autologous_gmp"] = "autologous_gmp"
    rd_failure_threshold: float = 0.50
    gmp_failure_threshold: float = 0.85
    context_of_use: str = "Low-Risk Advisory COU (Days 0-12 Early Drift Flagging)"
    model_version: str = "0.1.0"
    require_quality_unit_signoff: bool = True


@dataclass
class PipelineConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    imaging: ImagingConfig = field(default_factory=ImagingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    operational: OperationalConfig = field(default_factory=OperationalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load a YAML configuration file into a strongly-typed :class:`PipelineConfig`."""
    if path is None:
        return PipelineConfig()
    with Path(path).open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return PipelineConfig(
        experiment=ExperimentConfig(**raw.get("experiment", {})),
        imaging=ImagingConfig(**raw.get("imaging", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        operational=OperationalConfig(**raw.get("operational", {})),
    )
