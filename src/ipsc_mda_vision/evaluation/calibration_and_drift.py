"""Calibration (temperature scaling, PR-AUC, Brier, ECE), Hotelling T^2 drift, and coSMicQC."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import f as f_dist
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling for calibrated binary/multiclass probabilities."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([np.log(init_temp)], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).item())

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 50) -> "TemperatureScaler":
        logits_d = logits.detach().float()
        labels_d = labels.detach()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.1, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            scaled = logits_d / torch.exp(self.log_temp)
            if logits_d.ndim == 1:
                loss = F.binary_cross_entropy_with_logits(scaled, labels_d.float())
            else:
                loss = F.cross_entropy(scaled, labels_d.long())
            loss.backward()
            return loss

        optimizer.step(closure)
        return self

    def transform(self, logits: torch.Tensor) -> torch.Tensor:
        scaled = logits / torch.exp(self.log_temp)
        if logits.ndim == 1:
            return torch.sigmoid(scaled)
        return F.softmax(scaled, dim=-1)


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Brier score, ECE, sensitivity, and specificity."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    has_both = len(np.unique(yt)) > 1
    roc_auc = float(roc_auc_score(yt, yp)) if has_both else float("nan")
    pr_auc = float(average_precision_score(yt, yp)) if has_both else float("nan")
    brier = float(brier_score_loss(yt, yp))

    # Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (yp >= bins[i]) & (yp <= bins[i + 1] if i == n_bins - 1 else yp < bins[i + 1])
        if np.any(mask):
            ece += (mask.sum() / len(yt)) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))

    preds = (yp >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (yt == 1)))
    tn = int(np.sum((preds == 0) & (yt == 0)))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    fn = int(np.sum((preds == 0) & (yt == 1)))
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / max(len(yt), 1)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece": float(ece),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


class HotellingT2Monitor:
    """Multivariate Hotelling's T^2 anomaly and lifecycle drift detector for 99:1 GMP cohorts."""

    def __init__(self, alpha: float = 0.01, ridge_reg: float = 1e-2) -> None:
        self.alpha = alpha
        self.ridge_reg = ridge_reg
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.ucl_: float = float("inf")
        self.n_ref_: int = 0
        self.dim_: int = 0

    def fit(self, ref_embeddings: np.ndarray) -> "HotellingT2Monitor":
        """Fit baseline morphology distribution on passing reference GMP batches."""
        x = np.asarray(ref_embeddings, dtype=np.float64)
        self.n_ref_, self.dim_ = x.shape
        self.mean_ = x.mean(axis=0)
        centered = x - self.mean_
        cov = (centered.T @ centered) / max(self.n_ref_ - 1, 1)
        # Shrinkage regularization ensures invertibility when D >= N_ref
        cov_reg = cov + self.ridge_reg * np.eye(self.dim_, dtype=np.float64)
        self.inv_cov_ = np.linalg.pinv(cov_reg)

        # Calibrated F-distribution upper control limit (fallback to empirical quantile when N <= p)
        if self.n_ref_ > self.dim_ + 2:
            p = self.dim_
            n = self.n_ref_
            f_crit = float(f_dist.ppf(1.0 - self.alpha, p, n - p))
            self.ucl_ = (p * (n + 1) * (n - 1) / (n * (n - p))) * f_crit
        else:
            ref_t2 = self.score(x)
            self.ucl_ = float(np.quantile(ref_t2, 1.0 - self.alpha) * 1.35)
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.inv_cov_ is None:
            raise RuntimeError("HotellingT2Monitor must be fitted before scoring.")
        x = np.asarray(embeddings, dtype=np.float64)
        diff = x - self.mean_
        t2 = np.einsum("ni,ij,nj->n", diff, self.inv_cov_, diff)
        return t2.astype(np.float32)

    def predict_is_drift(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t2 = self.score(embeddings)
        return t2 > self.ucl_, t2


class CoSMicQCFilter:
    """Single-FOV microscopy QC pre-filter flagging defocus, saturation, and debris/contamination artifacts."""

    def __init__(
        self,
        min_std: float = 0.012,
        max_std: float = 0.35,
        max_high_freq_debris_ratio: float = 0.45,
    ) -> None:
        self.min_std = min_std
        self.max_std = max_std
        self.max_high_freq_debris_ratio = max_high_freq_debris_ratio

    def inspect_well(self, frames: np.ndarray) -> dict[str, float | bool]:
        """Inspect a well stack `(M_fov, T, C, H, W)` and flag artifactual fields of view."""
        arr = frames[:, :, 0] if frames.ndim == 5 else frames
        fov_stds = arr.std(axis=(-3, -2, -1))
        mean_std = float(fov_stds.mean())

        # High-frequency spike proxy for perinuclear/mycoplasma or unwashed floating debris artifacts
        dx = np.abs(np.diff(arr, axis=-1)).mean()
        dy = np.abs(np.diff(arr, axis=-2)).mean()
        hf_ratio = float((dx + dy) / max(mean_std, 1e-5))

        is_low_contrast = bool(mean_std < self.min_std)
        is_extreme_variance = bool(mean_std > self.max_std)
        is_contamination_risk = bool(hf_ratio > self.max_high_freq_debris_ratio * 2.5)
        passed = not (is_low_contrast or is_extreme_variance or is_contamination_risk)

        return {
            "qc_passed": passed,
            "mean_fov_std": mean_std,
            "high_freq_artifact_index": hf_ratio,
            "flag_low_contrast_defocus": is_low_contrast,
            "flag_extreme_variance": is_extreme_variance,
            "flag_contamination_or_debris": is_contamination_risk,
        }
