# Can Deep Learning Optimize iPSC Dopaminergic Differentiation?

> **Research Question:** Can AI recognize early visual signs of successful or unsuccessful stem-cell differentiation—and optimize human iPSC midbrain dopaminergic (mDA) differentiation?
>
> **Hypothesis:** A deep learning model trained on early live-cell morphological dynamics (Days 0–12) can accurately predict early macro-trajectory competence, pluripotency exit quality, and gross patterning drift during human induced pluripotent stem cell (iPSC) differentiation into midbrain dopaminergic neurons, enabling fail-fast triage, closed-loop chemical rescue, and multi-fidelity protocol optimization.

---

## Executive Summary & Core Thesis

Deep learning computer vision models trained on label-free, live-cell morphological dynamics are well positioned to predict **early macro-trajectory competence, pluripotency exit quality, and gross patterning drift** during the first **1 to 12 days** of human iPSC midbrain dopaminergic (mDA) differentiation—unlocking substantial reductions in wasted experimental capacity and manufacturing cost [[1]](docs/references.md).

**Decisive Biological Boundary Condition:** No peer-reviewed study has yet demonstrated an end-to-end label-free computer vision model that predicts **Day 40–60 mature A9 substantia nigra dopaminergic neuron yield** (`TH+`/`SOX6+`/`GIRK2+` and dopamine release) directly from early live-cell video dynamics across unseen donor lines. Centering research and translational strategy on this exact frontier—combining strong cross-lineage proof of concept with a disciplined appraisal of dopaminergic-specific biological bottlenecks—yields a rigorous, scientifically defensible program.

### Three Core Takeaways

1. **Every Technical Link Is Proven Cross-Lineage (2017–2026):** Label-free live imaging forecasts differentiation fate hours to >50 days ahead of terminal biomarkers across neural, retinal, cardiac, pancreatic, and myogenic lineages [[2]](docs/references.md). Notably, an April 2026 3D holotomography preprint (**DeepHOPE**) directly linked Day 0 colony morphology in Parkinson's disease patient hiPSCs to Day 15 midbrain dopaminergic progenitor (`LMX1A+`/`FOXA2+`) markers and reduced off-target serotonergic (`TPH2+`) and adrenergic (`DBH+`) contamination [[3]](docs/references.md).
2. **Temporal Dynamics Beat Static Snapshots and Enable Closed-Loop Rescue:** Spatiotemporal 3D modeling (`R(2+1)D-18`) cuts phenotypic misclassification errors by more than half compared to 2D frame-stacking (`8.5% -> 3.5%` error on a 2026 QPI benchmark) [[10]](docs/references.md). Live-cell trajectory classifiers shift operations from passive "fail-fast" triage to **closed-loop chemical rescue** (dynamically tuning `CHIR99021` WNT dosing) and **multi-fidelity Bayesian optimization** [[4]](docs/references.md).
3. **Dopaminergic Biology Dictates MIL Over Naive Single-Cell Tracking:** Two dopaminergic-specific bottlenecks—the **rostral subthalamic nucleus (STN) mimic** [[13]](docs/references.md) and the **Day 11/16 enzymatic replating discontinuity** [[15]](docs/references.md)—dictate a **well-level spatiotemporal Multiple Instance Learning (MIL)** pipeline anchored to caudal midbrain molecular ground truth (`EN1`, `APCDD1`, `SOX6`, `TH`) rather than uninterrupted single-cell tracking or `FOXA2`/`LMX1A` labels alone [[13]](docs/references.md).

---

## Proposed Closed-Loop Architecture

```mermaid
flowchart LR
    A["1. Label-Free Live Imaging<br/>Phase Contrast / QPI / 3D HT<br/>(Days 0-12 Time-Lapse)"] --> B["2. Spatiotemporal Vision Engine<br/>Self-Supervised Encoder (Cell-DINO / TAP)<br/>Temporal Aggregator (R(2+1)D / ViViT + MIL)<br/>Batch Norm (IFM LoRA + Pooled TVN) + Grad-CAM"]
    C["Offline Ground-Truth Calibration<br/>Day 16 EN1/APCDD1 FACS | NeuriTest RNA-seq<br/>Day 50 TH+ / VISTA-FISH"] -.-> B
    B --> D["3. Yield Optimization Actions<br/>A. Fail-Fast Triage<br/>B. Adaptive CHIR99021 / FGF18 Rescue<br/>C. Multi-Fidelity Bayesian Opt."]
    D --> E["4. Human Quality Unit Gate<br/>cGMP Review & Approval<br/>(21 CFR 211.22(c))"]
```

---

## Headline Operational & Economic Impact

Anchored to published failure rates (Jerber et al.: ~25% line failure across 215 iPSC lines over 52 days [[36]](docs/references.md)), autologous cell therapy manufacturing cost models (BioProcessTools: `$90,000–$150,000`/batch, 5–15% failure rate, `$12,000–$25,000` release QC [[23]](docs/references.md)), and robotic Bayesian optimization benchmarks (Kanda et al.: 111 days, 143 conditions [[122]](docs/references.md)):

| Operational Context | Baseline | Vision-Guided Intervention | Modeled Impact |
| :--- | :--- | :--- | :--- |
| **R&D Multi-Line Screening** (100 iPSC lines, 52 days) | 5,200 well-days; 75.0% completed success | Day 12 triage (85% sens. / 90% spec.) -> 4,050 well-days | **-22.1% well-days**; completed-run success **75.0% -> 94.7%** |
| **Autologous GMP Passive Triage** (\$120k base, 12% fail) | \$136,364 effective COGS / successful dose | Day 10 triage (80% fail detection, 65% post-Day 10 cost avoided) | **\$127,855/dose (-\$8,509)** (`-$6,382 to -$10,636` across \$90k–\$150k) |
| **Autologous GMP Active Rescue** (\$120k base, 12% -> 4% fail) | \$136,364 effective COGS / successful dose | Real-time WNT/FGF18 rescue lowering failure rate to 4% | **\$125,000/dose (-\$11,364)** (`-$8,523 to -$14,205` across \$90k–\$150k) |
| **Protocol Optimization Campaign** (Robotic BO) | 120 days (3 x 40d rounds, 144 conditions) | 4 x 10d vision-proxy rounds (192 cond.) + 1 x 40d validation (48 cond.) | **-33.3% cycle time** (120d -> 80d) with +33% parameter coverage |

---

## Repository Documentation Structure

| Document | Contents |
| :--- | :--- |
| [01 — Clinical & Economic Stakes](docs/01-clinical-and-economic-stakes.md) | 2025–2026 clinical landscape (AMCHEPRY, bemdaneprocel, STEM-PD, sasineprocel), Jerber et al. line variability, GMP COGS sensitivity equations, and R&D vs. `n = 1` GMP specificity asymmetry |
| [02 — Biological Feasibility](docs/02-biological-feasibility.md) | Caudal ventral midbrain specification, WNT (`CHIR99021`) morphogen cliff & rostral STN mimic, Day 11/16 enzymatic replating discontinuity, and the **3-Tier Prediction Feasibility Hierarchy** |
| [03 — Cross-Lineage Evidence Base](docs/03-cross-lineage-evidence.md) | Quantitative synthesis of 2017–2026 label-free prediction benchmarks (DeepHOPE, Yang, Schöb, Feeney, Hojo, Matsumoto, Asano/Lee, Afting/Kegeles, Zhu, Buggenthin) with scope & caveats |
| [04 — Computer Vision & Experimental Pipeline](docs/04-cv-and-experimental-pipeline.md) | Optical hardware trade-offs (Incucyte, Livecyte, HoloMonitor M4, Tomocube HT-X1), 3-level ground-truth linkage (`APCDD1+`, `PITX3`, VISTA-FISH), `R(2+1)D`/ViViT + MIL + Cell-DINO/TAP + IFM/TVN, and 3 closed-loop modes |
| [05 — Methodological Pitfalls & Regulatory Framework](docs/05-pitfalls-and-regulatory.md) | 4 technical traps (LODO/LOBO & RTG leakage, washing/density shortcuts, 99:1 GMP class imbalance, optical observability ceiling) and 2025–2026 FDA/EMA guidance + 21 CFR 211.22(c) compliance |
| [06 — Presentation Storyboard & Q&A Defense](docs/06-presentation-storyboard-and-qa.md) | Recommended 12-slide talk blueprint (15–20 min) and 6 rehearsed defenses to tough biological, ML, CV, biomanufacturing, and QA/regulatory objections |
| [References](docs/references.md) | Complete bibliography (149 works cited from the project proposal) |

---

## Deep Learning Codebase (`ipsc_mda_vision`)

The PyTorch implementation under [`src/ipsc_mda_vision/`](src/ipsc_mda_vision/) turns the proposal's architecture into a runnable, auditable pipeline:

```text
├── configs/
│   └── default.yaml                      # Imaging, model, LODO/LOBO CV, and GMP settings
├── scripts/
│   └── train.py                          # CLI training, auditing, and closed-loop demo runner
├── src/ipsc_mda_vision/
│   ├── config.py                         # Dataclass configs + YAML loader
│   ├── cli.py / pipeline.py              # End-to-end TAP pretraining, LODO/LOBO training & audits
│   ├── data/
│   │   ├── dataset.py                    # Multi-FOV WellTrajectoryDataset & real CSV manifest loader
│   │   └── synthetic_livecell.py         # Biophysical iPSC colony simulator (with plate/wash/donor confounders)
│   ├── preprocessing/
│   │   ├── normalization.py              # Meniscus detrending, post-wash variance norm, Pooled TVN
│   │   ├── ifm_simulator.py              # Phase-contrast halo, meniscus & non-affine gamma IFM physics
│   │   └── spectral_features.py          # 2D Fourier Structure Factor S(q) & confluence baseline
│   ├── models/
│   │   ├── encoders.py                   # R(2+1)D, Factorized ViViT, 2D channel-stack baseline & TAP
│   │   ├── lora.py                       # IFM LoRA adapters & frozen-weight SHA-256 GMP lock
│   │   ├── mil_head.py                   # Gated Attention MIL well aggregator across FOVs
│   │   ├── multimodal.py                 # Gated fusion with sparse spent-media / APCDD1 FACS anchors
│   │   └── model.py                      # Hierarchical 3-tier DopaminergicTrajectoryNet & multi-task loss
│   ├── evaluation/
│   │   ├── splits.py                     # Strict Leave-One-Donor-Out (LODO) & Leave-One-Batch-Out (LOBO)
│   │   ├── confounders.py                # Rank-to-Group (RTG) leakage audit, 3D Grad-CAM & S(q) check
│   │   └── calibration_and_drift.py      # Temperature scaling, PR-AUC/Brier/ECE, Hotelling's T^2 & coSMicQC
│   ├── closed_loop/
│   │   ├── triage_and_rescue.py          # Mode 1 triage (R&D vs. n=1 GMP asymmetry), Mode 2 CHIR rescue & COGS
│   │   └── bayesian_opt.py               # Mode 3 Multi-Fidelity GP Bayesian Optimization
│   └── governance/
│       └── gmp_audit.py                  # Frozen-weight 21 CFR 211.22(c) / FDA Credibility advisory gate
└── tests/                                # Unit & end-to-end integration suite
```

### Quickstart

```bash
# 1. Create virtual environment & install package
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the full unit & integration test suite
pytest -v

# 3. Run TAP pretraining + LODO cross-validation + 2D ablation + RTG/Grad-CAM/GMP demo
python scripts/train.py --config configs/default.yaml

# 4. Run on your own microscopy dataset manifest (see load_manifest_samples in dataset.py)
python scripts/train.py --config configs/default.yaml --manifest path/to/manifest.csv --cv lodo
```

