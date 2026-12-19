"""Validation splits, confounder audits (RTG, Grad-CAM, S(q)), calibration, and GMP drift checks."""

from ipsc_mda_vision.evaluation.calibration_and_drift import (
    CoSMicQCFilter,
    HotellingT2Monitor,
    TemperatureScaler,
    compute_calibration_metrics,
)
from ipsc_mda_vision.evaluation.confounders import (
    audit_cellular_attribution,
    compute_rank_to_group_score,
    compute_spatiotemporal_gradcam,
)
from ipsc_mda_vision.evaluation.splits import (
    LeaveOneBatchOutSplitter,
    LeaveOneDonorOutSplitter,
    assert_no_hierarchical_leakage,
)

__all__ = [
    "CoSMicQCFilter",
    "HotellingT2Monitor",
    "LeaveOneBatchOutSplitter",
    "LeaveOneDonorOutSplitter",
    "TemperatureScaler",
    "assert_no_hierarchical_leakage",
    "audit_cellular_attribution",
    "compute_calibration_metrics",
    "compute_rank_to_group_score",
    "compute_spatiotemporal_gradcam",
]
