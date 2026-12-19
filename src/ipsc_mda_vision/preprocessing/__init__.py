"""Physics-aware preprocessing, Pooled TVN batch correction, IFM optics simulator, and S(q) spectral baselines."""

from ipsc_mda_vision.preprocessing.ifm_simulator import PhaseContrastIFMAugmentor
from ipsc_mda_vision.preprocessing.normalization import (
    PooledTVNormalizer,
    detrend_meniscus_shading,
    post_wash_variance_normalize,
    preprocess_well_frames,
)
from ipsc_mda_vision.preprocessing.spectral_features import (
    ConfluenceSpectralBaseline,
    compute_fourier_structure_factor,
    extract_well_spectral_features,
)

__all__ = [
    "ConfluenceSpectralBaseline",
    "PhaseContrastIFMAugmentor",
    "PooledTVNormalizer",
    "compute_fourier_structure_factor",
    "detrend_meniscus_shading",
    "extract_well_spectral_features",
    "post_wash_variance_normalize",
    "preprocess_well_frames",
]
