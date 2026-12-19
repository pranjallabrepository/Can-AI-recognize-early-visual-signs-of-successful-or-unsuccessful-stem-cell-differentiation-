"""Tests for closed-loop triage/rescue, COGS modeling, Multi-Fidelity BO, drift, and GMP gate."""

import numpy as np
import pytest
import torch

from ipsc_mda_vision.closed_loop import (
    MultiFidelityProtocolOptimizer,
    evaluate_operational_policy,
    simulate_operational_economics,
)
from ipsc_mda_vision.evaluation import CoSMicQCFilter, HotellingT2Monitor, TemperatureScaler, compute_calibration_metrics
from ipsc_mda_vision.governance import GMPAdvisoryGate
from ipsc_mda_vision.models import DopaminergicTrajectoryNet, freeze_model_for_gmp


def test_operational_asymmetry_and_mode2_rescue() -> None:
    # Low competence well behaves differently in R&D vs autologous GMP
    rd_dec = evaluate_operational_policy(
        well_id="W01", competence_prob=0.20, tier2_probs=(0.2, 0.6, 0.2), setting="rd_screen"
    )
    gmp_dec = evaluate_operational_policy(
        well_id="W01", competence_prob=0.10, tier2_probs=(0.2, 0.6, 0.2), setting="autologous_gmp"
    )
    assert rd_dec.action == "TERMINATE_EARLY_RND_TRIAGE"
    assert gmp_dec.action == "CONFIRMATORY_APCDD1_FACS_AND_RESCUE_REVIEW"

    # Under-caudalized trajectory triggers bounded CHIR boost increase
    under_dec = evaluate_operational_policy(
        well_id="W02", competence_prob=0.92, tier2_probs=(0.75, 0.20, 0.05), setting="autologous_gmp"
    )
    assert under_dec.mode == "mode2_adaptive_rescue"
    assert 0.5 <= under_dec.recommended_chir_boost_delta_um <= 1.5

    # Over-caudalized trajectory triggers CHIR reduction + earlier FGF18/IWP2
    over_dec = evaluate_operational_policy(
        well_id="W03", competence_prob=0.92, tier2_probs=(0.05, 0.20, 0.75), setting="autologous_gmp"
    )
    assert over_dec.recommended_chir_boost_delta_um < 0.0
    assert over_dec.recommended_fgf18_shift_days < 0.0


def test_cogs_economics_matches_proposal_benchmarks() -> None:
    econ = simulate_operational_economics(base_batch_cost_usd=120_000.0)
    assert abs(econ["cogs_baseline_usd"] - 136_363.64) < 1.0
    assert abs(econ["cogs_passive_triage_usd"] - 127_854.55) < 1.0
    assert abs(econ["cogs_active_rescue_usd"] - 125_000.0) < 1.0


def test_multi_fidelity_bo_proposes_valid_candidates() -> None:
    bo = MultiFidelityProtocolOptimizer(seed=0)
    bo.observe(np.array([3.5, 4.0, 250.0, 11.0]), yield_score=0.72, fidelity=0)
    bo.observe(np.array([6.5, 5.0, 300.0, 12.0]), yield_score=0.81, fidelity=0)
    bo.observe(np.array([6.5, 5.0, 300.0, 12.0]), yield_score=0.78, fidelity=1)

    batch = bo.suggest_batch(batch_size=3, n_candidates=128)
    assert batch.shape == (3, 4)
    lo = np.array(bo.space.lows)
    hi = np.array(bo.space.highs)
    assert np.all(batch >= lo - 1e-6) and np.all(batch <= hi + 1e-6)


def test_calibration_drift_cosmicqc_and_gmp_gate() -> None:
    logits = torch.tensor([-2.0, -1.0, 1.2, 2.5, -0.5, 1.8])
    labels = torch.tensor([0, 0, 1, 1, 0, 1])
    scaler = TemperatureScaler().fit(logits, labels)
    probs = scaler.transform(logits).detach().numpy()
    metrics = compute_calibration_metrics(labels.numpy(), probs)
    assert metrics["roc_auc"] > 0.9
    assert 0.0 <= metrics["brier"] <= 0.5

    rng = np.random.default_rng(3)
    ref = rng.normal(0.0, 0.25, size=(40, 16))
    mon = HotellingT2Monitor(alpha=0.01).fit(ref)
    in_drift, _ = mon.predict_is_drift(rng.normal(0.0, 0.25, size=(4, 16)))
    ood_drift, _ = mon.predict_is_drift(rng.normal(4.0, 0.25, size=(4, 16)))
    assert not np.all(in_drift)
    assert np.all(ood_drift)

    qc = CoSMicQCFilter()
    assert qc.inspect_well(np.full((2, 4, 1, 32, 32), 0.5, dtype=np.float32))["flag_low_contrast_defocus"]

    model = DopaminergicTrajectoryNet(encoder_type="r2plus1d", num_frames=4, embed_dim=16, mil_hidden_dim=8)
    # Unfrozen model must be rejected by GMPAdvisoryGate
    with pytest.raises(RuntimeError, match="eval\\(\\) mode|online learning"):
        GMPAdvisoryGate(model=model, approved_sha256="deadbeef")

    sha = freeze_model_for_gmp(model)
    with pytest.raises(RuntimeError, match="checksum|mismatch"):
        GMPAdvisoryGate(model=model, approved_sha256="wrong_digest")

    gate = GMPAdvisoryGate(model=model, approved_sha256=sha, drift_monitor=HotellingT2Monitor().fit(rng.normal(0.0, 0.5, size=(30, 16))))
    rec = gate.evaluate_well(np.random.rand(2, 4, 1, 32, 32).astype(np.float32), well_id="W09", batch_lot_id="LOT-01")
    assert rec.quality_unit_review_required is True
    assert rec.human_approval_status == "PENDING_QUALITY_UNIT_REVIEW"
    assert rec.weights_frozen_verified is True
