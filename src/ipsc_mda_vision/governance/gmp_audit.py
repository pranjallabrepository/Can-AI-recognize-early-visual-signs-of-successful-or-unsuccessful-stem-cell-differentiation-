"""FDA 7-Step Credibility Framework & 21 CFR 211.22(c) Quality Unit Advisory Gate.

Enforces two binding GMP requirements from the 2025-2026 regulatory trajectory:
  1. Deployed models must remain strictly frozen (no self-updating/online learning) and
     match a validated SHA-256 weight checksum under formal change control.
  2. Quality Unit accountability cannot be delegated to an algorithm: every prediction
     is emitted as an advisory record requiring explicit human Quality Unit review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch

from ipsc_mda_vision.closed_loop.triage_and_rescue import OperationalDecision, evaluate_operational_policy
from ipsc_mda_vision.evaluation.calibration_and_drift import CoSMicQCFilter, HotellingT2Monitor
from ipsc_mda_vision.models.lora import compute_model_sha256


@dataclass
class GMPBatchEvaluationRecord:
    timestamp_utc: str
    batch_lot_id: str
    well_id: str
    context_of_use: str
    model_version: str
    model_sha256: str
    weights_frozen_verified: bool
    qc_summary: dict[str, Any]
    hotelling_t2_score: float | None
    hotelling_drift_alert: bool
    advisory_decision: dict[str, Any]
    quality_unit_review_required: bool = True
    human_approval_status: str = "PENDING_QUALITY_UNIT_REVIEW"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GMPAdvisoryGate:
    """Frozen-model advisory wrapper producing 21 CFR 211.22(c)-compliant evaluation records."""

    def __init__(
        self,
        model: torch.nn.Module,
        approved_sha256: str,
        context_of_use: str = "Low-Risk Advisory COU (Days 0-12 Early Drift Flagging)",
        model_version: str = "0.1.0",
        qc_filter: CoSMicQCFilter | None = None,
        drift_monitor: HotellingT2Monitor | None = None,
        gmp_failure_threshold: float = 0.85,
    ) -> None:
        self.model = model
        self.approved_sha256 = approved_sha256
        self.context_of_use = context_of_use
        self.model_version = model_version
        self.qc_filter = qc_filter or CoSMicQCFilter()
        self.drift_monitor = drift_monitor
        self.gmp_failure_threshold = gmp_failure_threshold

        self._verify_frozen_and_checksum()

    def _verify_frozen_and_checksum(self) -> str:
        if self.model.training:
            raise RuntimeError(
                "GMP violation: model must be in eval() mode (no active dropout/batchnorm updates)."
            )
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError(
                "GMP violation (21 CFR 211.22(c)): online learning / requires_grad=True is prohibited."
            )
        current_digest = compute_model_sha256(self.model)
        if current_digest != self.approved_sha256:
            raise RuntimeError(
                f"GMP change-control mismatch: expected SHA-256 {self.approved_sha256[:12]}..., "
                f"found {current_digest[:12]}..."
            )
        return current_digest

    @torch.no_grad()
    def evaluate_well(
        self,
        frames: np.ndarray,
        well_id: str,
        batch_lot_id: str,
        aux_anchors: np.ndarray | None = None,
    ) -> GMPBatchEvaluationRecord:
        digest = self._verify_frozen_and_checksum()
        qc_summary = self.qc_filter.inspect_well(frames)

        x = torch.from_numpy(frames[None].astype(np.float32))
        aux_t = torch.from_numpy(aux_anchors[None].astype(np.float32)) if aux_anchors is not None else None
        out = self.model(x, aux_anchors=aux_t)

        comp_prob = float(torch.sigmoid(out["tier1_logits"])[0].item())
        t2_probs_arr = torch.softmax(out["tier2_logits"], dim=-1)[0].cpu().numpy()
        well_emb = out["well_embedding"].cpu().numpy()

        t2_score: float | None = None
        drift_flag = False
        if self.drift_monitor is not None:
            is_drift, scores = self.drift_monitor.predict_is_drift(well_emb)
            t2_score = float(scores[0])
            drift_flag = bool(is_drift[0])

        decision: OperationalDecision = evaluate_operational_policy(
            well_id=well_id,
            competence_prob=comp_prob,
            tier2_probs=(float(t2_probs_arr[0]), float(t2_probs_arr[1]), float(t2_probs_arr[2])),
            setting="autologous_gmp",
            gmp_failure_threshold=self.gmp_failure_threshold,
        )

        return GMPBatchEvaluationRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            batch_lot_id=batch_lot_id,
            well_id=well_id,
            context_of_use=self.context_of_use,
            model_version=self.model_version,
            model_sha256=digest,
            weights_frozen_verified=True,
            qc_summary=qc_summary,
            hotelling_t2_score=t2_score,
            hotelling_drift_alert=drift_flag,
            advisory_decision=decision.to_dict(),
            quality_unit_review_required=True,
            human_approval_status="PENDING_QUALITY_UNIT_REVIEW",
        )
