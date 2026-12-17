# 03 — Cross-Lineage Evidence Base (2017–2026)

Between 2023 and late 2026, live-cell computer vision progressed from classifying *already differentiated* cells in static images to **prospective trajectory forecasting**—surpassing both trained human experts and live fluorescent genetic reporters days to weeks before canonical lineage markers emerge [[2]](references.md).

---

## Lead Time & Accuracy Summary Across Landmark Benchmarks

### Prediction Lead Time: Early Vision Check vs. Molecular Endpoint

| Study | Lineage | Early AI Prediction Timepoint | Target Molecular Endpoint | Lead Time |
| :--- | :--- | :--- | :--- | :--- |
| **Waisman et al. (2019)** [[9]](references.md) | PSC Pluripotency Exit | **20 min** | Early onset | Hours |
| **DeepHOPE (Apr 2026)** [[3]](references.md) | **PD-hiPSC -> mDAPs** (Dopaminergic) | **Day 0** (pre-induction) & <24 h | **Day 15** `LMX1A+`/`FOXA2+` | **15 days** |
| **Afting et al. (2025/2026)** [[7]](references.md) | Retinal Organoid (RPE / Lens) | **11 h** (RPE) / **4.5 h** (Lens) | Day 4 RPE | ~30–33 h before human discernibility |
| **Yang et al. (2023)** [[1]](references.md) | Cardiomyocytes (`cTnT+`) | **0–12 h** (CHIR dose); Day 6; Day 12 | Day 12 `cTnT+` | ~11.5 days |
| **Feeney et al. (May 2026)** [[6]](references.md) | Cardiomyocytes (`cTnT+`) | **Day 1** | Day 12 `cTnT+` (>70% vs. <40%) | **11 days** (outperforms `cTnT-GFP` Days 7–9) |
| **Schöb et al. (2026)** [[2]](references.md) | Definitive Endoderm -> β-Cell | **53 h** | Day 4 `CXCR4+` (34-day β-cell) | ~43 hours to Day 4; 32 days to endpoint |
| **Kegeles et al. (2020)** [[74]](references.md) | Retinal Organoids | **Day 5** | Day 9 `Rx+` | 4 days |
| **Matsumoto et al. (Aug 2025)** [[62]](references.md) | Hypothalamic-Pituitary Organoids | **Day 9** | Day 40 pituitary fate | **31 days** |
| **Asano et al. (2024) / Lee et al. (2026)** [[70]](references.md) | Hypothalamic-Pituitary Organoids | **Day 30** | Day 100 ACTH secretion (`RAX`) | **70 days** |
| **Hojo et al. (July 2025)** [[8]](references.md) | Human iPSCs -> Muscle Stem Cells | **Days 24–34** | **Day 82** `MYF5+` | **~48–58 days** |

### Reported Label-Free Classification Accuracies

- **Schöb et al. (2026) — 53h Post-Wash (Clone-level):** `100.0%` (Binary; `90.3% ± 8.6%` patch-level) [[2]](references.md)
- **Waisman et al. (2019) — 20 min PSC Exit:** `>99.0%` (Binary) [[9]](references.md)
- **DeepHOPE (2026) — 3D HT Pluripotency Exit:** `96.8%` (Binary; vendor-reported blind test accuracy on germ-layer pluripotency exit [[65]](references.md); PD-hiPSC Day 0–15 mDAP linkage validated via marker correlation [[3]](references.md))
- **Schöb et al. (2026) — 53h Bright-Aug (Clone-level):** `96.7%` (Binary; `81.0% ± 18.6%` patch-level) [[2]](references.md)
- **Zhu et al. (2021) — Day 0.5–1 NSC Brightfield:** `92.3%` (Multi-lineage; average `AUC = 0.95`) [[5]](references.md)
- **Kegeles et al. (2020) — Day 5 Retinal Organoid:** `84.0%` (`AUC = 0.91`) vs. **Human Expert Baseline: `67% ± 6%`** [[74]](references.md)
- **Matsumoto et al. (2025) — Day 9 HP Organoid:** `79% ± 3%` (Binary; outperforms 4 human researchers, who match performance only at Day 15) [[62]](references.md)
- **Asano et al. (2024) / Lee et al. (2026) — Day 30 HP Organoid:** `70%` (2024 ensemble) / `70.57% ± 1.09%` (2026 Triplet-ViT, 3-Class grading) [[70]](references.md)

---

## Detailed Study Breakdown & Translational Lessons

| Study | Model System & Lineage | Imaging Modality | Model Architecture | Early Horizon | Quantitative Performance & Caveats | Direct Lesson for Dopaminergic Differentiation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepHOPE (Apr 2026)**, *bioRxiv preprint* [[3]](references.md) | Human PSCs -> 3 germ layers & **5 PD/HD patient hiPSC lines -> Day 15 mDAPs** | 3D Refractive Index Holotomography (~150 nm, low photon dose) | 3D-RI DNN + UMAP/Leiden + Grad-CAM | **Day 0** (pre-induction) & <24 h cytoskeletal shift | Up to **96.8%** blind accuracy on germ-layer pluripotency exit [[65]](references.md); Day 0 Pundiff aligned with Day 15 `LMX1A`/`FOXA2` and reduced `DBH+`/`TPH2+` contaminants across 5 lines (**no Day 50 `TH+`/`SOX6+` endpoint**) | **Closest direct evidence:** Links Day 0 mechanical flattening (apical-to-basal F-actin shift) to Day 15 mDAP purity and lower serotonergic dyskinesia-risk contamination [[3]](references.md) |
| **Yang et al. (2023)**, *Cell Discov.* [[1]](references.md) | Human PSCs -> Cardiomyocytes (`cTnT+`) | Live-cell brightfield (1,152 streams, >7.2M snaps) | Multi-stage: RF (Day 0), LogReg (0–12 h), ResNeSt-101 + Grad-CAM (Day 6), pix2pix (Day 12) | **0–12 hours** for `CHIR99021` dose classification | Rescued under/over-dosed CHIR wells in real time; ML-guided chemical screen discovered **CDK8 inhibitor BI-1347** conferring CHIR-overdose resistance | **Closed-loop template:** Dopaminergic patterning relies on the exact same small molecule (`CHIR99021`) [[56]](references.md); early brightfield dynamics flag WNT mis-dosing early enough to intervene |
| **Schöb et al. (2026)**, *Sci. Rep.* [[2]](references.md) | 6 patient hiPSC clones -> Definitive Endoderm (Stage 1 of 34-d β-cell pipeline) | Incucyte 10x hourly phase-contrast (136,488 images) | EfficientNet-V2-S (leave-one-clone-out CV) + LRP-β + Fourier $S(q)$ | **53 hours** (predicting Day 4 `CXCR4 > 84%`) | **96.7% clone / 81.0% ± 18.6% patch** (brightness-aug); **100.0% clone / 90.3% ± 8.6% patch** (post-wash variance-norm). Caveat: small `n = 6` clones caused timepoint swings (72 h: `83.3%`) | **Clone-level generalization works**—and exposes how routine wet-lab washing alters image variance and dictates preprocessing strategy |
| **Feeney et al. (May 2026)**, *Biotechnol. Bioeng.* [[6]](references.md) | Human PSCs -> Cardiomyocytes (`cTnT+`) | Temporal phase-contrast | Random projection embedding + Linear Discriminant Analysis (LDA) | **Day 1** (predicting Day 12 `cTnT+` >70% vs. <40%) | Strong ROC-AUC starting Day 1, outperforming a live **`cTnT-GFP` reporter** heuristic that gave limited information until Days 7–9 | **Counters the "just use a GFP reporter" objection:** Morphological dynamics detect fate divergence days before canonical genetic reporters switch on |
| **Hojo et al. (July 2025)**, *Sci. Rep.* [[8]](references.md) | Human iPSCs -> Muscle stem cells (`MYF5+`) | Phase-contrast (5,712 images, 34 wells, 6 experiments) | 2D Fast Fourier Transform (100-D spectral vector) + Random Forest | **Days 24–34** (~50+ days before Day 82 endpoint) | Median **AUC 0.76** at Day 24 (low yield <10%); median **AUC 0.86** at Days 31–34 (high yield >20%); high-frequency FFT tracked cell density | Demonstrates **~50-day-ahead forecasting** in slow human iPSC differentiation and validates spatial-frequency (FFT) baselines |
| **Matsumoto et al. (Aug 2025)**, *Cell Rep. Methods* [[62]](references.md) | Human iPSCs -> Hypothalamic-pituitary organoids | Phase-contrast | Fine-tuned CNN + attention maps | **Day 9** (predicting Day 40 pituitary fate) | **79% ± 3%** validation accuracy at Day 9, outperforming 4 human researchers (comparable only at Day 15); organoid surface contour identified as key cue | Validates multi-week (31-day-ahead) neural organoid forecasting relevant to 3D midbrain organoid pipelines |
| **Asano et al. (2024) & Lee et al. (2026)** [[70]](references.md) | Human ESCs -> Hypothalamic-pituitary organoids (`RAX::VENUS`) | Brightfield (1,500 Day-30 images; 300 test) | EfficientNetV2-S + ViT ensemble (2024); Triplet-ViT (2026) | **Day 30** (predicting Day 100 ACTH secretion via `RAX`) | **70%** (2024 ensemble) and **70.57% ± 1.09%** (2026 Triplet-ViT) on 3-class grading; deployed **without fluorescence** after training on reporter labels | Shows how **reporter-trained deep models can be distilled** into label-free clinical screening tools |
| **Afting et al. (2025/2026)**, *PLOS Biol.* & **Kegeles et al. (2020)** [[7]](references.md) | Medaka fish PSCs (Afting) & mouse ESCs (Kegeles) -> Retinal organoids | Automated brightfield time-lapse (988 orgs, 117,249 frames; Kegeles: 1,209 orgs) | CNN ensembles vs. human experts & tabular ML | **11 h** (RPE) / **4.5 h** (Lens) [Afting]; **Day 5 -> Day 9 `Rx+`** [Kegeles] | Afting: **F1 > 0.85 (~0.9)** ~30–33 h before human discernibility; Kegeles: **84% accuracy (AUC 0.91)** vs. human experts **67% ± 6%** (non-human PSC models) | Raw deep visual features decisively beat both human experts and handcrafted morphometrics—though translation to human neural organoids requires human validation |
| **Zhu et al. (2021)**, *Nat. Commun.* & **Buggenthin et al. (2017)**, *Nat. Methods* [[5]](references.md) | Neural stem cells (Zhu) & murine HSPCs (Buggenthin) | Single-cell brightfield (>59,000 NSCs; ~1.7M HSPC patches) | Deep CNNs (Zhu); CNN–RNN on tracked lineages (Buggenthin) | **0.5–1 day** (Zhu); up to **3 cell generations early** (Buggenthin) | Zhu: **92.3%** brightfield accuracy (avg **AUC 0.95**); Buggenthin: **AUC > 0.75** from first ~25% of cell cycle, beating RF/SVM on 87 handcrafted features | Establishes both early neural brightfield separability and the historical foundation of **spatial-CNN + temporal-sequence** lineage forecasting |
