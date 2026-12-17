# 04 — Designing the Computer Vision and Experimental Pipeline

This blueprint translates the cross-lineage evidence and dopaminergic developmental constraints into a concrete, four-part experimental and modeling architecture.

---

## 1. Choosing the Right Live-Cell Imaging Modality

Every live-cell imaging modality balances spatial resolution, phototoxicity, multi-well throughput, and data volume [[80]](references.md). Because human iPSCs and neuroepithelial progenitors are exquisitely light-sensitive across 12- to 60-day protocols [[81]](references.md), live fluorescent dyes are unsuitable for clinical production, and optical exposure must remain strictly label-free. *(Platform specifications below reflect vendor datasheets and published instrumentation benchmarks.)*

| Modality & Representative Platform | Contrast Physics & Resolution | Illumination & Phototoxicity Profile | Vessel Compatibility & Throughput | Key Strengths | Critical Limitations for mDA Pipelines |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **In-Incubator HD Phase Contrast** (e.g., Sartorius Incucyte S3 / SX5 / CX3) [[81]](references.md) | Qualitative phase contrast; `2.82 µm/px` (4x), `1.24 µm/px` (10x), `0.62 µm/px` (20x) [[85]](references.md) | Stationary cells inside incubator; transmitted LED + optional low-phototoxicity NIR channel [[81]](references.md) | Up to **6 microplates (6–384 well)** or T-25 to T-225 flasks in parallel; 43.6 TB storage [[81]](references.md) | Highest parallel multi-donor/multi-condition throughput; optional 21 CFR Part 11 audit module; public **LIVECell** benchmark (5,239 images, >1.6M cells) built on Incucyte [[84]](references.md) | Optical **halo artifacts**, well-edge meniscus shading, qualitative intensity prone to cross-microscope domain shift; 2D only (CX3 adds spinning-disk confocal for 3D organoids) [[84]](references.md) |
| **Ptychographic QPI** (Phasefocus Livecyte) [[82]](references.md) | Quantitative optical phase shift / dry mass; up to `0.4 µm` lateral resolution (20x); `2 × 2 mm` FOV (10x) [[82]](references.md) | Low-power 650 nm laser diode (`30 µW/mm² = 3 mW/cm²`); negligible phototoxicity [[82]](references.md) | Standard 6- to 96-well plates (no special inserts); up to 1 image / 13 s [[82]](references.md) | Halo-free quantitative dry mass, cell thickness, and high-contrast single-cell tracking; up to 7 correlative fluorescence channels [[82]](references.md) | Single-plate capacity per run (lower parallel throughput than 6-plate Incucyte) [[82]](references.md) |
| **Digital Holographic QPI** (PHI HoloMonitor M4) [[90]](references.md) | Digital holography / 3D optical thickness; `1 µm` lateral resolution; `567 × 567 µm` FOV (20x) [[91]](references.md) | Ultra-low-energy 635 nm diode (`0.2 mW/cm²`); 24/7 inside standard incubator [[90]](references.md) | 24- or 96-well plates (requires specialized HoloLid to stabilize meniscus) [[92]](references.md) | Ultra-gentle illumination; compact enough for standard incubators; exports >30 quantitative single-cell 3D morphometrics [[94]](references.md) | Small FOV and specialized optical lids restrict rapid multi-plate screening [[91]](references.md) |
| **3D Low-Coherence Holotomography (HT)** (Tomocube HT-X1 / Plus / MAX; Nanolive CX-A) [[80]](references.md) | 3D refractive index (RI) tomography; `~150–155 nm` lateral / `~947 nm` axial (HT-X1); `200 × 200 × 400 nm` (CX-A) [[3]](references.md) | Low-coherence 444 nm LED + DMD (520/660 nm optional); low photon dose, minimal phototoxicity [[3]](references.md) | HT-X1 Plus scans 96-well plate in `<30 min` (`308 × 308 µm` FOV); HT-X1 MAX (Nov 2026) images **500 µm-deep live organoids in ~15 s** [[97]](references.md) | Directly measures 3D colony thickness, F-actin–driven flattening, nuclei, and organelles label-free—validated on PD-hiPSC mDAPs (**DeepHOPE**) [[3]](references.md) | Massive volumetric data footprint (**~100 GB per organoid** [[80]](references.md)); higher capital cost and lower multi-plate concurrency than phase contrast |

### Recommended Tiered Dual-Modality Strategy

Deploy **in-incubator HD phase contrast** (10x/20x, 1- to 2-hour intervals) as the high-throughput production backbone across multi-donor panels, `CHIR99021` titrations, and GMP adherent flasks [[2]](references.md), while running **QPI or 3D holotomography** on a deeply phenotyped discovery cohort to measure physical ground-truth invariants (dry mass, 3D colony flattening) and calibrate absorbance/phase standardization—mirroring Schaub et al.'s quantitative bright-field absorbance microscopy (QBAM), which cut release-assay variability by 1–2 orders of magnitude [[101]](references.md).

---

## 2. Solving the Ground-Truth Linkage Problem

Because enzymatic replating at Day 11/16 severs single-cell continuity [[15]](references.md), ground-truth supervision should be structured across three complementary levels matched to each developmental phase:

1. **Well- and Batch-Level Weak Supervision (Primary Scalable Path):**
   - Link each well's **Days 0–11** (and **Days 11–16**) live-cell video stream to multi-metric quantitative ground truth at **Day 16**:
     - Quadruple-positive `FOXA2+`/`LMX1A+`/`OTX2+`/`EN1+` intracellular FACS [[102]](references.md)
     - July 2026 benchmarked caudal VM surface marker **`APCDD1+`** (`~4.6%` false positives; enriched grafts with **3.7-fold higher surviving human cellularity**) [[17]](references.md)
     - `PAX6+` (<5%) and `BARHL1`/`PITX2` off-target readouts [[22]](references.md)
     - Whole-transcriptome **NeuriTest** scoring [[22]](references.md)
   - Pair with sister-well terminal maturation to **Days 45–60** (`TH+`/`FOXA2+`/`SOX6+`/`GIRK2+` purity, HPLC dopamine release, and MEA electrophysiology [[14]](references.md)).

2. **Genetic Reporter Distillation (R&D Training Only):**
   - During algorithm development, leverage CRISPR knock-in reporter iPSC lines—`TH-GFP` or `TH-Cre` [[103]](references.md), and ideally **`PITX3-GFP` / `PITX3+ALDH+`** (because `PITX3` is mesencephalic DA-specific whereas `LMX1A` bleeds into diencephalic STN [[105]](references.md))—to collect dense longitudinal training signals.
   - **Essential Caveats:** Reporter constructs can exhibit ectopic timing (e.g., `IRES-Cre` expressing earlier and more broadly than endogenous `TH` [[104]](references.md)) or subtly alter neuronal stress vulnerability [[107]](references.md), and genetic editing is unusable on clinical autologous cells. Reporters therefore serve strictly to train a **label-free model that runs without fluorescence at inference** (following Asano et al.'s `RAX::VENUS`-free deployment [[70]](references.md)).

3. **Single-Cell Correlative Spatial Registration (Post-Replating Subtype Discovery):**
   - For the post-replating maturation window (**Days 16–45**), adapt **VISTA-FISH** (Nov 2025 bioRxiv preprint [[64]](references.md)), in which dual-SMAD human iPSC-derived neural progenitors were cultured inside a custom PDMS gasket (preventing fiducial overgrowth) directly on **10x Genomics Xenium** glass slides, recorded via live-cell video, and then fixed and spatially registered to **5,000-gene spatial transcriptomics + immunostaining**.
   - Bridges single-cell live morphodynamics directly to `SOX6+` A9, `CALB1+` A10, `BARHL1+` STN, and `TPH2+` serotonergic transcriptomic identities [[3]](references.md).

---

## 3. Spatiotemporal Deep Learning & Foundation Models

Two architectural design principles emerge from 2024–2026 empirical benchmarks:

### Empirical Benchmarks Supporting Spatiotemporal 3D + Physics-Aware Normalization

1. **Temporal Scaling — 2D Channel-Stacking vs. 3D Spatiotemporal CNN (QPI, `n = 1,874`, 6 cell states [[10]](references.md)):**
   - At **3 frames:** 2D `EfficientNet-B0` = `90.1%` (`9.9%` err) vs. 3D `R(2+1)D-18` = `92.2%` (`7.8%` err).
   - At **11 frames:** 2D `EfficientNet-B0` saturates at `91.5%` (`8.5%` err), whereas factorized 3D `R(2+1)D-18` scales to **`96.5%` (`3.5%` err)**—a **59% reduction in misclassifications** (`24 -> 10` errors, `+5.0 pp` accuracy).
   - `3 -> 11` frame gains in `R(2+1)D-18` are driven by dynamic phenotypes: **Necroptosis `+10.7 pp`**, **Apoptosis `+4.8 pp`**, vs. **Mitosis `+1.8 pp`** (static-dominated).

2. **Fixing Plate Batch Effects on Microscopy Vision Foundation Models (`Cell-DINO`, `BBBC021` [[121]](references.md)):**
   - Frozen Cell-DINO (Raw / Per-Plate Linear Scaled): `81.6%` Not-Same-Compound (NSC), `67.4%` Out-of-Batch (NSCB). Per-plate linear intensity scaling produced **`0.999` cosine similarity** to raw embeddings (no gain) because tile standardization mathematically cancels positive affine transforms.
   - Frozen Cell-DINO + Non-Affine Sqrt Scaling (NSCB): actively degrades to **`58.7%`**.
   - **IFM Physics-Simulated LoRA Fine-Tuning (Raw NSC):** lifts raw accuracy from `81.6%` -> **`90.6%`**.
   - **Frozen Cell-DINO + Pooled TVN Control Normalization:** reaches **`98.1%` (NSC)** and **`93.5%` (strict out-of-batch NSCB)**.

### Core Architectural Choices

- **End-to-End Multi-FOV Patch/Video Modeling + Attention-Based MIL:** In the Cell Behavior Video Classification Challenge (CBVCC 2025/2026) [[108]](references.md), methods split between tracking-derived classifiers (`Cellpose-SAM` [[110]](references.md) + `Trackastra` [[111]](references.md), `Cell-TRACTR` [[113]](references.md), GNNs [[114]](references.md)) and end-to-end 3D CNN / Video Swin models. Because human iPSC floor-plate cultures reach **90–100% confluence by Days 7–12** [[47]](references.md) where dense contact triggers rapid identity switches [[88]](references.md), deploy an end-to-end spatiotemporal encoder over multi-FOV patch sequences—**factorized 3D CNN `R(2+1)D`** [[10]](references.md) or **factorized Video Vision Transformer (`ViViT` / `Video Swin`)** [[109]](references.md)—aggregated to the well level via **Attention-Based Multiple Instance Learning (MIL)** [[18]](references.md) to output calibrated trajectory probabilities and spatial attention maps.
- **Self-Supervised Pretraining + Physics-Aware Batch Normalization:** **Cell-DINO** (DINOv2 adapted to microscopy) beat supervised CNNs and SimCLR using only **1% of available annotations** [[119]](references.md), while **Time Arrow Prediction (TAP)** [[120]](references.md) pretrains dense spatiotemporal representations on unlabeled 2D+time videos by predicting forward vs. reversed temporal order. Pair this with **Image Formation Model (IFM) LoRA fine-tuning** and **reference control-well normalization (pooled TVN)** [[121]](references.md). Because Cell-DINO/BBBC021 are fluorescence benchmarks, **adapting and validating IFM simulation for phase-contrast halo and meniscus physics** is an explicit engineering priority for the dopaminergic study.

---

## 4. Closing the Loop: From Early Prediction to Yield Optimization

To move from passive failure detection to active yield improvement, deploy three escalating closed-loop operational modes:

1. **Mode 1 — Fail-Fast Triage & Colony Selection:** Screen out mechanically compromised iPSC colonies at Day 0 prior to induction (DeepHOPE [[3]](references.md)) or halt failing differentiations by Days 7–12 before spending on post-Day 16 maturation cytokines and release QC panels [[22]](references.md).
2. **Mode 2 — In-Run Adaptive Chemical Rescue (Real-Time Process Control):** Adapt Yang et al.'s (2023) brightfield `CHIR99021` rescue framework [[1]](references.md) to Kim et al.'s biphasic WNT/FGF18 protocol [[14]](references.md): when live-cell dynamics between **Days 2–6** signal under-caudalized (rostral drift) or hyper-proliferative/over-caudalized (hindbrain `TPH2+`) trajectories, recommend a bounded adjustment to Day 4–9 `CHIR99021` boost concentration/duration or earlier `FGF8b`/`FGF18` + `IWP2` timing [[13]](references.md).
3. **Mode 3 — Multi-Fidelity Robotic Bayesian Optimization (Donor-Specific Protocol Discovery):**
   - **Benchmark:** Kanda, Tsuzuki et al. (*eLife*, 2022) paired humanoid **LabDroid Maholo** with Batch Bayesian Optimization across a 200M-combination 7-parameter space, running **143 conditions in 111 days** to boost iPSC-RPE pigmentation yield by **88%** (baseline `0.43 ± 0.02` -> validated `0.81`, peak `0.83`) [[122]](references.md).
   - **Emerging Autonomous Systems:** **BioMARS** (2025 preprint; multi-agent LLMs + VLM anomaly checking cutting false positives by 83% from 8.7% to 1.4%, ~90% less hands-on time, 12–18% lower culture CV—note open peer-review evaluations flagged numerical discrepancies between text and plots in its offline RPE benchmark, so treat it as an emerging architecture rather than a settled benchmark [[126]](references.md)); **MOMbot** (2026 preprint; online active learning with real-time optics [[128]](references.md)); and **Mytos iDEM** (commercial GMP closed T-flask automation claiming up to 90% less cleanroom hands-on time [[21]](references.md)).
   - **Integration:** Using the **Day 10–12 vision score** as a fast, low-fidelity proxy inside a **Multi-Fidelity Batch Bayesian Optimization** loop [[12]](references.md) lets robotic platforms screen far more donor-specific WNT/SHH/FGF18 schedules before committing to 40- to 50-day endpoint validations [[4]](references.md).
