"""CLI entrypoint for training, auditing, and running closed-loop optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ipsc_mda_vision.config import load_config
from ipsc_mda_vision.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ipsc-mda-vision",
        description="Label-free spatiotemporal MIL pipeline for iPSC midbrain dopaminergic differentiation.",
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional CSV manifest of real well videos.")
    parser.add_argument("--encoder", type=str, choices=["r2plus1d", "vivit", "2d_stack"], default=None)
    parser.add_argument("--cv", type=str, choices=["lodo", "lobo"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-tap", action="store_true", help="Skip Time Arrow Prediction pretraining.")
    parser.add_argument("--no-2d-baseline", action="store_true", help="Skip 2D channel-stack baseline ablation.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config if Path(args.config).exists() else None)
    if args.encoder is not None:
        cfg.model.encoder_type = args.encoder  # type: ignore[assignment]
    if args.cv is not None:
        cfg.training.cv_strategy = args.cv  # type: ignore[assignment]
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.max_folds is not None:
        cfg.training.max_folds = args.max_folds
    if args.output_dir is not None:
        cfg.experiment.output_dir = args.output_dir

    summary = run_pipeline(
        cfg=cfg,
        manifest_csv=args.manifest,
        pretrain_tap=not args.no_tap,
        compare_2d_baseline=not args.no_2d_baseline,
        run_closed_loop_demo=True,
    )
    print(
        json.dumps(
            {
                "encoder_type": summary["encoder_type"],
                "cv_strategy": summary["cv_strategy"],
                "mean_tier1_accuracy": round(summary["mean_tier1_accuracy"], 4),
                "mean_tier2_accuracy": round(summary["mean_tier2_accuracy"], 4),
                "mean_tier3_en1_mae": round(summary["mean_tier3_en1_mae"], 4),
                "mean_tier3_a9_mae": round(summary["mean_tier3_a9_mae"], 4),
                "spectral_baseline_tier1_accuracy": round(summary["spectral_baseline_tier1_accuracy"], 4),
                "spectral_baseline_tier2_accuracy": round(summary["spectral_baseline_tier2_accuracy"], 4),
                "attribution_audit": summary["attribution_audit"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
