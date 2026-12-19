"""End-to-end training, TAP pretraining, LODO/LOBO cross-validation, auditing, and closed-loop demo."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

from ipsc_mda_vision.closed_loop import (
    MultiFidelityProtocolOptimizer,
    simulate_operational_economics,
)
from ipsc_mda_vision.config import PipelineConfig
from ipsc_mda_vision.data import (
    SyntheticCohortConfig,
    WellSample,
    WellTrajectoryDataset,
    collate_well_batch,
    generate_synthetic_cohort,
    load_manifest_samples,
)
from ipsc_mda_vision.evaluation import (
    HotellingT2Monitor,
    LeaveOneBatchOutSplitter,
    LeaveOneDonorOutSplitter,
    TemperatureScaler,
    audit_cellular_attribution,
    compute_calibration_metrics,
    compute_rank_to_group_score,
    compute_spatiotemporal_gradcam,
)
from ipsc_mda_vision.governance import GMPAdvisoryGate
from ipsc_mda_vision.models import (
    MultiTaskTrajectoryLoss,
    TimeArrowPretrainer,
    build_model,
    freeze_model_for_gmp,
)
from ipsc_mda_vision.preprocessing import (
    ConfluenceSpectralBaseline,
    PhaseContrastIFMAugmentor,
    PooledTVNormalizer,
    preprocess_well_frames,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _preprocess_samples(samples: list[WellSample], cfg: PipelineConfig) -> list[WellSample]:
    processed: list[WellSample] = []
    for s in samples:
        proc_frames = preprocess_well_frames(
            s.frames,
            washed_pre_imaging=s.washed_pre_imaging,
            detrend_meniscus=cfg.imaging.detrend_meniscus,
            use_post_wash_variance_norm=cfg.imaging.use_post_wash_variance_norm,
        )
        processed.append(
            WellSample(
                well_id=s.well_id,
                donor_id=s.donor_id,
                clone_id=s.clone_id,
                batch_id=s.batch_id,
                frames=proc_frames,
                tier1_competent=s.tier1_competent,
                tier2_wnt_regime=s.tier2_wnt_regime,
                tier3_en1_apcdd1=s.tier3_en1_apcdd1,
                tier3_a9_yield=s.tier3_a9_yield,
                is_control_well=s.is_control_well,
                washed_pre_imaging=s.washed_pre_imaging,
                chir_dose_um=s.chir_dose_um,
                aux_anchors=s.aux_anchors,
                reporter_trajectory=s.reporter_trajectory,
            )
        )
    return processed


def _run_tap_pretraining(
    model: torch.nn.Module,
    train_loader: DataLoader,
    ifm_augmentor: PhaseContrastIFMAugmentor | None,
    epochs: int,
    lr: float,
) -> list[float]:
    if epochs <= 0:
        return []
    tap = TimeArrowPretrainer(model.fov_encoder, embed_dim=model.embed_dim)  # type: ignore[arg-type]
    optimizer = torch.optim.AdamW(tap.parameters(), lr=lr, weight_decay=1e-4)
    tap.train()
    accs: list[float] = []
    for _ in range(epochs):
        epoch_acc = []
        for batch in train_loader:
            x = batch["frames"]
            if ifm_augmentor is not None:
                x = ifm_augmentor(x)
            optimizer.zero_grad()
            loss, acc = tap.forward_loss(x)
            loss.backward()
            optimizer.step()
            epoch_acc.append(acc)
        accs.append(float(np.mean(epoch_acc)))
    return accs


def _train_one_fold(
    cfg: PipelineConfig,
    train_samples: list[WellSample],
    test_samples: list[WellSample],
    encoder_override: str | None = None,
    pretrain_tap: bool = True,
) -> dict[str, Any]:
    train_ds = WellTrajectoryDataset(train_samples)
    test_ds = WellTrajectoryDataset(test_samples)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        collate_fn=collate_well_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        collate_fn=collate_well_batch,
    )

    model = build_model(cfg, encoder_override=encoder_override)
    ifm_aug = PhaseContrastIFMAugmentor() if cfg.imaging.apply_ifm_augmentation else None

    tap_history: list[float] = []
    if pretrain_tap and (encoder_override or cfg.model.encoder_type) != "2d_stack":
        tap_history = _run_tap_pretraining(
            model, train_loader, ifm_aug, cfg.training.tap_pretrain_epochs, cfg.training.learning_rate
        )

    pos_count = max(sum(s.tier1_competent for s in train_samples), 1)
    neg_count = max(len(train_samples) - pos_count, 1)
    criterion = MultiTaskTrajectoryLoss(
        tier1_weight=cfg.training.tier1_loss_weight,
        tier2_weight=cfg.training.tier2_loss_weight,
        tier3_en1_weight=cfg.training.tier3_en1_loss_weight,
        tier3_a9_weight=cfg.training.tier3_a9_loss_weight,
        reporter_distill_weight=cfg.training.reporter_distill_weight,
        tier1_pos_weight=neg_count / pos_count,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay
    )

    for _ in range(cfg.training.epochs):
        model.train()
        for batch in train_loader:
            frames = batch["frames"]
            if ifm_aug is not None:
                frames = ifm_aug(frames)
            aux = batch["aux_anchors"] if cfg.model.use_multimodal_fusion else None
            optimizer.zero_grad()
            out = model(frames, aux_anchors=aux)
            loss, _ = criterion(out, batch)
            loss.backward()
            optimizer.step()

    # Collect train & test predictions
    def _collect(loader: DataLoader) -> dict[str, Any]:
        model.eval()
        logits_t1, probs_t1, logits_t2, pred_en1, pred_a9, embs = [], [], [], [], [], []
        y1_list, y2_list, y3_en1_list, y3_a9_list = [], [], [], []
        donors, batches, ctrl_flags = [], [], []
        with torch.no_grad():
            for batch in loader:
                aux = batch["aux_anchors"] if cfg.model.use_multimodal_fusion else None
                out = model(batch["frames"], aux_anchors=aux)
                logits_t1.append(out["tier1_logits"])
                probs_t1.append(torch.sigmoid(out["tier1_logits"]))
                logits_t2.append(out["tier2_logits"])
                pred_en1.append(out["tier3_en1_apcdd1"])
                pred_a9.append(out["tier3_a9_mean"])
                embs.append(out["well_embedding"])

                y1_list.append(batch["tier1_competent"])
                y2_list.append(batch["tier2_wnt_regime"])
                y3_en1_list.append(batch["tier3_en1_apcdd1"])
                y3_a9_list.append(batch["tier3_a9_yield"])
                donors.extend(batch["donor_id"])
                batches.extend(batch["batch_id"])
                ctrl_flags.extend(batch["is_control_well"])
        return {
            "logits_t1": torch.cat(logits_t1),
            "probs_t1": torch.cat(probs_t1).numpy(),
            "logits_t2": torch.cat(logits_t2),
            "pred_t2": torch.cat(logits_t2).argmax(dim=-1).numpy(),
            "pred_en1": torch.cat(pred_en1).numpy(),
            "pred_a9": torch.cat(pred_a9).numpy(),
            "embs": torch.cat(embs).numpy(),
            "y1": torch.cat(y1_list).numpy(),
            "y2": torch.cat(y2_list).numpy(),
            "y3_en1": torch.cat(y3_en1_list).numpy(),
            "y3_a9": torch.cat(y3_a9_list).numpy(),
            "donors": donors,
            "batches": batches,
            "ctrl_flags": ctrl_flags,
        }

    train_eval = _collect(train_loader)
    test_eval = _collect(test_loader)

    # Temperature calibration fitted on training logits
    scaler = TemperatureScaler().fit(train_eval["logits_t1"], torch.from_numpy(train_eval["y1"]))
    cal_probs_t1 = scaler.transform(test_eval["logits_t1"]).detach().numpy()

    # Pooled TVN batch correction fitted solely on reference control wells in train
    tvn = PooledTVNormalizer().fit(train_eval["embs"], train_eval["batches"], train_eval["ctrl_flags"])
    test_embs_tvn = tvn.transform(test_eval["embs"], test_eval["batches"])
    train_embs_tvn = tvn.transform(train_eval["embs"], train_eval["batches"])

    rtg_raw_batch = compute_rank_to_group_score(train_eval["embs"], train_eval["batches"])
    rtg_tvn_batch = compute_rank_to_group_score(train_embs_tvn, train_eval["batches"])
    rtg_raw_donor = compute_rank_to_group_score(train_eval["embs"], train_eval["donors"])
    rtg_tvn_donor = compute_rank_to_group_score(train_embs_tvn, train_eval["donors"])

    cal_metrics = compute_calibration_metrics(
        test_eval["y1"],
        cal_probs_t1,
        threshold=cfg.operational.rd_failure_threshold,
    )
    tier2_acc = float(accuracy_score(test_eval["y2"], test_eval["pred_t2"]))
    en1_mae = float(np.mean(np.abs(test_eval["pred_en1"] - test_eval["y3_en1"])))
    a9_mae = float(np.mean(np.abs(test_eval["pred_a9"] - test_eval["y3_a9"])))

    return {
        "model": model,
        "train_eval": train_eval,
        "test_eval": test_eval,
        "test_embs_tvn": test_embs_tvn,
        "tap_acc_final": tap_history[-1] if tap_history else None,
        "temperature": scaler.temperature,
        "tier1_metrics": cal_metrics,
        "tier2_accuracy": tier2_acc,
        "tier3_en1_mae": en1_mae,
        "tier3_a9_mae": a9_mae,
        "rtg_batch_raw": rtg_raw_batch,
        "rtg_batch_tvn": rtg_tvn_batch,
        "rtg_donor_raw": rtg_raw_donor,
        "rtg_donor_tvn": rtg_tvn_donor,
    }


def run_pipeline(
    cfg: PipelineConfig,
    manifest_csv: str | Path | None = None,
    pretrain_tap: bool = True,
    compare_2d_baseline: bool = True,
    run_closed_loop_demo: bool = True,
    synthetic_cfg: SyntheticCohortConfig | None = None,
) -> dict[str, Any]:
    """Execute full LODO/LOBO training, baseline comparison, confounder/Grad-CAM audit, and GMP demo."""
    set_seed(cfg.experiment.seed)
    out_dir = Path(cfg.experiment.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if manifest_csv is not None:
        raw_samples = load_manifest_samples(
            manifest_csv,
            image_size=(cfg.imaging.image_height, cfg.imaging.image_width),
        )
    else:
        sc = synthetic_cfg or SyntheticCohortConfig(
            fovs_per_well=cfg.imaging.fovs_per_well,
            num_frames=cfg.imaging.num_frames,
            height=cfg.imaging.image_height,
            width=cfg.imaging.image_width,
            pixel_size_um=cfg.imaging.pixel_size_um,
            aux_dim=cfg.model.aux_anchor_dim,
            seed=cfg.experiment.seed,
        )
        raw_samples = generate_synthetic_cohort(sc)

    samples = _preprocess_samples(raw_samples, cfg)
    splitter = (
        LeaveOneDonorOutSplitter() if cfg.training.cv_strategy == "lodo" else LeaveOneBatchOutSplitter()
    )

    fold_results: list[dict[str, Any]] = []
    baseline_2d_results: list[dict[str, Any]] = []
    spectral_t1_accs: list[float] = []
    spectral_t2_accs: list[float] = []

    last_fold_artifacts: dict[str, Any] = {}

    for fold_idx, (held_out, train_s, test_s) in enumerate(splitter.split(samples)):
        if fold_idx >= cfg.training.max_folds:
            break

        # 1. Confluence + 2D-FFT S(q) baseline benchmark
        spec_base = ConfluenceSpectralBaseline(pixel_size_um=cfg.imaging.pixel_size_um).fit(train_s)
        p1_spec, p2_spec = spec_base.predict_proba(test_s)
        y1_test = np.array([s.tier1_competent for s in test_s], dtype=int)
        y2_test = np.array([s.tier2_wnt_regime for s in test_s], dtype=int)
        spectral_t1_accs.append(float(accuracy_score(y1_test, (p1_spec >= 0.5).astype(int))))
        spectral_t2_accs.append(float(accuracy_score(y2_test, p2_spec.argmax(axis=1))))

        # 2. Primary spatiotemporal MIL model
        res = _train_one_fold(cfg, train_s, test_s, pretrain_tap=pretrain_tap)
        fold_results.append(
            {
                "held_out": held_out,
                "tier1_metrics": res["tier1_metrics"],
                "tier2_accuracy": res["tier2_accuracy"],
                "tier3_en1_mae": res["tier3_en1_mae"],
                "tier3_a9_mae": res["tier3_a9_mae"],
                "tap_acc_final": res["tap_acc_final"],
                "rtg_batch_raw": res["rtg_batch_raw"],
                "rtg_batch_tvn": res["rtg_batch_tvn"],
                "rtg_donor_raw": res["rtg_donor_raw"],
                "rtg_donor_tvn": res["rtg_donor_tvn"],
            }
        )
        last_fold_artifacts = {"res": res, "train_samples": train_s, "test_samples": test_s}

        # 3. Optional 2D channel-stacking baseline ablation
        if compare_2d_baseline:
            res_2d = _train_one_fold(
                cfg, train_s, test_s, encoder_override="2d_stack", pretrain_tap=False
            )
            baseline_2d_results.append(
                {
                    "held_out": held_out,
                    "tier1_accuracy": res_2d["tier1_metrics"]["accuracy"],
                    "tier2_accuracy": res_2d["tier2_accuracy"],
                }
            )

    # Grad-CAM & Fourier S(q) attribution audit on last held-out fold
    last_model = last_fold_artifacts["res"]["model"]
    test_sample_0 = last_fold_artifacts["test_samples"][0]
    x_audit = torch.from_numpy(test_sample_0.frames[None].astype(np.float32))
    gradcam = compute_spatiotemporal_gradcam(last_model, x_audit, target="tier1")
    attribution_audit = audit_cellular_attribution(
        test_sample_0.frames[None], gradcam, pixel_size_um=cfg.imaging.pixel_size_um
    )

    # GMP Advisory Gate + Hotelling's T^2 drift monitoring
    train_eval = last_fold_artifacts["res"]["train_eval"]
    passing_mask = train_eval["y1"] == 1
    ref_embs = train_eval["embs"][passing_mask] if np.any(passing_mask) else train_eval["embs"]
    drift_monitor = HotellingT2Monitor(alpha=0.01).fit(ref_embs)
    approved_sha = freeze_model_for_gmp(last_model)
    gmp_gate = GMPAdvisoryGate(
        model=last_model,
        approved_sha256=approved_sha,
        context_of_use=cfg.operational.context_of_use,
        model_version=cfg.operational.model_version,
        drift_monitor=drift_monitor,
        gmp_failure_threshold=cfg.operational.gmp_failure_threshold,
    )
    gmp_record = gmp_gate.evaluate_well(
        frames=test_sample_0.frames,
        well_id=test_sample_0.well_id,
        batch_lot_id=test_sample_0.batch_id,
    )

    # Optional Mode 3 Multi-Fidelity Bayesian Optimization + COGS economics summary
    closed_loop_summary: dict[str, Any] = {}
    if run_closed_loop_demo:
        mf_bo = MultiFidelityProtocolOptimizer(seed=cfg.experiment.seed)
        # Seed with low-fidelity Day 10-12 vision scores from cohort and high-fidelity endpoints
        for s in samples[:8]:
            params = np.array([s.chir_dose_um, 4.0, 250.0, 11.0], dtype=np.float64)
            mf_bo.observe(params, yield_score=s.tier3_en1_apcdd1, fidelity=0)
        for s in samples[:3]:
            params = np.array([s.chir_dose_um, 4.0, 250.0, 11.0], dtype=np.float64)
            mf_bo.observe(params, yield_score=s.tier3_a9_yield, fidelity=1)
        next_protocols = mf_bo.suggest_batch(batch_size=3, n_candidates=256)
        closed_loop_summary = {
            "gmp_sample_advisory_record": gmp_record.to_dict(),
            "mode3_suggested_protocols": next_protocols.tolist(),
            "mode3_parameter_names": list(mf_bo.space.names),
            "autologous_gmp_cogs_120k": simulate_operational_economics(120_000.0),
        }

    summary = {
        "experiment": cfg.experiment.name,
        "cv_strategy": cfg.training.cv_strategy,
        "encoder_type": cfg.model.encoder_type,
        "num_samples": len(samples),
        "num_folds_evaluated": len(fold_results),
        "mean_tier1_accuracy": float(np.mean([f["tier1_metrics"]["accuracy"] for f in fold_results])),
        "mean_tier2_accuracy": float(np.mean([f["tier2_accuracy"] for f in fold_results])),
        "mean_tier3_en1_mae": float(np.mean([f["tier3_en1_mae"] for f in fold_results])),
        "mean_tier3_a9_mae": float(np.mean([f["tier3_a9_mae"] for f in fold_results])),
        "spectral_baseline_tier1_accuracy": float(np.mean(spectral_t1_accs)),
        "spectral_baseline_tier2_accuracy": float(np.mean(spectral_t2_accs)),
        "baseline_2d_stack": baseline_2d_results,
        "attribution_audit": attribution_audit,
        "folds": fold_results,
        "closed_loop_demo": closed_loop_summary,
    }

    report_path = out_dir / "metrics_summary.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    # Save frozen GMP-ready checkpoint
    ckpt_path = out_dir / "model_frozen_gmp.pt"
    torch.save({"state_dict": last_model.state_dict(), "sha256": approved_sha}, ckpt_path)
    return summary
