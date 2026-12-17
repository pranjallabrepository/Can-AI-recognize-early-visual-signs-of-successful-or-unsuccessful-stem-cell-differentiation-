# 06 — Presentation Storyboard & Anticipated Q&A Playbook

## Recommended 12-Slide Deck Structure (15–20 Minute Talk)

| Slide # | Slide Title / Objective | Primary Visual or Table | Core Spoken Message ("So What?") | Target Time |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Title & Research Question** | Clean title slide + subtle live-cell phase-contrast loop or headline stat | State the exact research question upfront and preview a nuanced thesis: *"Yes for early trajectory and rescue—with one decisive biological boundary."* | `0:45` |
| **2** | **The 2026 Clinical Inflection Point** | Clinical landscape table (AMCHEPRY Mar 2026, bemdaneprocel Ph3, STEM-PD Jul 2026, ANPD001 Ph1/2a) | Parkinson's cell therapy has crossed into conditional approval and Phase 3—making manufacturing reproducibility the central translational bottleneck [[19]](references.md). | `1:30` |
| **3** | **The Variability & Cost Crisis** | Jerber et al. 25% line failure callout + Autologous (`$90k–$150k`) vs. Allogeneic COGS comparison | One in four iPSC lines fails neuronal induction [[36]](references.md), and current endpoint QC (`FACS`/RNA-seq) is destructive and weeks too late [[8]](references.md). | `1:30` |
| **4** | **Dopaminergic Biology & The Two Hard Bottlenecks** | Developmental Trajectory & Divergence Schematic | Walk through the narrow WNT (`CHIR99021`) morphogen cliff, the deceptive `FOXA2+`/`LMX1A+`/`BARHL1+` STN mimic [[13]](references.md), and why Day 11/16 passaging breaks single-cell tracking [[15]](references.md). | `2:00` |
| **5** | **What Vision Can—and Cannot—Predict** | 3-Tier Prediction Feasibility Matrix (`Tier 1 High` -> `Tier 3 Exploratory`) | Demonstrate biological rigor: Tiers 1–2 (pluripotency exit, neuralization, WNT drift) are strongly supported; Tier 3 (`EN1+` vs. `BARHL1+`, A9 vs. A10) is an open empirical test. | `1:15` |
| **6** | **Cross-Lineage Proof: Early Prediction Works** | Cross-Lineage Lead-Time & Accuracy Dashboard | Summarize 2019–2026 benchmarks: DeepHOPE (Day 0 -> Day 15 PD-hiPSC mDAPs [[3]](references.md)), Schöb 2026 (53 h, 96.7–100% clone [[2]](references.md)), Feeney 2026 (Day 1 beats GFP [[6]](references.md)), Hojo 2025 (~50d early [[8]](references.md)), and organoid CNNs beating human experts [[7]](references.md). | `2:00` |
| **7** | **Optical Hardware Trade-Offs** | Compact 4-row Modality Comparison Table (Incucyte vs. Livecyte vs. HoloMonitor vs. Tomocube HT-X1) | Justify a tiered imaging strategy: in-incubator phase contrast for scalable throughput paired with QPI/3D holotomography for discovery and physical calibration [[81]](references.md). | `1:15` |
| **8** | **Why Dynamics & Physics-Aware Normalization Win** | 2D vs. 3D QPI & Cell-DINO Batch-Correction Benchmark | Show that spatiotemporal 3D models cut errors by more than half (`8.5% -> 3.5%` [[10]](references.md)) and that IFM LoRA + pooled TVN overcomes plate batch shift (`98.1%` NSC / `93.5%` NSCB [[121]](references.md)). | `2:00` |
| **9** | **Proposed End-to-End Closed-Loop Pipeline** | Four-Module Closed-Loop Architecture Schematic | Trace live imaging -> `DINOv2`/`TAP` + `R(2+1)D`/`ViViT` + Attention-MIL -> multi-level ground truth (`EN1`/`APCDD1`, NeuriTest, VISTA-FISH) -> Yang-style `CHIR99021` rescue & Multi-Fidelity BO [[11]](references.md). | `2:00` |
| **10** | **Quantified Yield, Cost, and Cycle-Time Gains** | Three-Layer Operational ROI & Cycle-Time Scorecard | Contrast R&D triage (`-22.1%` well-days) against `n = 1` autologous GMP economics (`-$6k–$14k`/dose), explaining why active rescue beats blind discard for patient batches [[4]](references.md). | `1:30` |
| **11** | **Validation Rigor & 2026 GMP Governance** | 2-column checklist: Scientific Safeguards (`LODO`/`LOBO`, `LRP-β`, anomaly detection) vs. FDA/EMA Rules | Cite the Jan 2025 FDA 7-Step AI Credibility Framework [[143]](references.md), Jan 2026 FDA–EMA Principles [[146]](references.md), and April 2026 Warning Letter mandating human Quality Unit verification [[147]](references.md). | `1:30` |
| **12** | **Experimental Roadmap & Take-Home Message** | 3-Phase milestone timeline (Phase 1: Multi-donor dataset + LODO Tier 1–2; Phase 2: STN/A9 observability test; Phase 3: Closed-loop CHIR/MF-BO pilot) | Close by answering the title question cleanly: *"AI won't replace developmental biology—it turns live microscopy into an early-warning compass that rescues yield before cells commit to the wrong fate."* | `1:00` |

---

## Anticipated Tough Q&A Playbook

Concise, 30-second spoken defenses to the six hardest objections from domain reviewers:

### 1. Stem Cell Biologist
> **Objection:** *"Kirkeby et al. showed even FOXA2+/LMX1A+ protein staining fails to separate subthalamic mimics from true midbrain progenitors—how could brightfield pixels possibly do better?"*

**Defense:**
> "That is the exact biological boundary condition of our hypothesis. We explicitly do not assume brightfield alone can resolve `EN1+` midbrain from `BARHL1+` subthalamic progenitors at Day 10. That is why we stratify targets into three tiers: Day 0–7 pluripotency exit and neuralization (already linked to Day 15 mDAP purity and lower `TPH2+` contamination in DeepHOPE [[3]](references.md)), Days 4–10 WNT dose-response dynamics (adapting Yang et al.'s 0–12 h CHIR classifier [[11]](references.md)), and an empirical Tier 3 test anchored directly to `EN1+`/`APCDD1+` FACS and Day 50 `TH+`/`SOX6+` endpoints [[14]](references.md). If label-free dynamics hit an observability floor at the STN fork, our framework fuses sparse spent-media or Day 11 `APCDD1` readouts rather than overpromising."

### 2. Developmental Neuroscientist
> **Objection:** *"Dopaminergic protocols dissociate and replate cells at Day 11 and Day 16—how can you train a trajectory model if you lose every single cell's identity halfway through?"*

**Defense:**
> "Exactly—single-cell lineage tracking breaks at enzymatic passaging, which is why we reject naive single-cell track-to-endpoint architectures. Instead, we formulate early prediction as well-level Attention-Based Multiple Instance Learning (MIL) [[18]](references.md): the spatiotemporal encoder reads collective dynamics across multiple fields of view from Days 0–11 and maps them directly to Day 16 progenitor QC (`FOXA2`/`LMX1A`/`OTX2`/`EN1`, `APCDD1`, NeuriTest) and paired sister-well Day 50 `TH+`/`SOX6+` yields [[17]](references.md). For single-cell mechanistic linkage after replating (Days 16–45), correlative platforms like VISTA-FISH now connect live video directly to 5,000-gene Xenium spatial transcriptomics in the exact same neurons [[64]](references.md)."

### 3. Machine Learning Reviewer
> **Objection:** *"How do you know your model isn't just memorizing donor cell lines, counting confluence, or keying off cell-washing debris?"*

**Defense:**
> "Those are the three classic confounders in bioimage ML, and we engineer against all three. First, we enforce strict Leave-One-Donor-Out (LODO) and Leave-One-Batch-Out (LOBO) cross-validation—never splitting patches from the same clone across train and test—and audit latent spaces with Rank-to-Group (RTG) confounder scores [[2]](references.md). Second, following Schöb et al. (2026), we lock imaging timing relative to media washes and benchmark variance normalization against brightness augmentation [[2]](references.md). Third, we benchmark against simple confluence baselines and inspect LRP-β / Grad-CAM attribution maps plus Fourier Structure Factor $S(q)$ curves to verify the network relies on cellular architecture rather than empty-well background [[2]](references.md)."

### 4. Computer Vision Researcher
> **Objection:** *"Why incur the complexity of 3D spatiotemporal networks (R(2+1)D, ViViT) instead of fine-tuning a frozen 2D DINOv2 backbone on single Day 5 frames?"*

**Defense:**
> "Biologically, stem cell fate transitions are fundamentally kinetic—G1 cell-cycle slowing (DEEP-MAP [[58]](references.md)), rapid 24-hour F-actin colony flattening (DeepHOPE [[3]](references.md)), and rosette interkinetic nuclear migration velocity [[60]](references.md) are invisible in a static frame. Empirically, Alizada et al. (Aug 2026 preprint) compared 2D channel-stacking (`EfficientNet-B0`) against a factorized 3D spatiotemporal CNN (`R(2+1)D-18`) on label-free QPI sequences: the 2D model saturated at `91.5%` accuracy (`8.5%` error), while `R(2+1)D-18` scaled to `96.5%` accuracy (`3.5%` error)—cutting misclassifications by more than half [[10]](references.md). Our hybrid design uses a self-supervised microscopy encoder (Cell-DINO or TAP [[119]](references.md)) for low-shot spatial features feeding a lightweight temporal transformer or `R(2+1)D` head."

### 5. Biomanufacturing Leader
> **Objection:** *"Aspen Neuroscience already runs an ML assay—NeuriTest RNA-seq—on autologous Parkinson's batches. Why add computer vision?"*

**Defense:**
> "They are complementary rather than competing. NeuriTest is a high-resolution endpoint release assay performed on harvested Day 17–22 DANPCs to verify whole-transcriptome identity and maturity without custom animal testing [[22]](references.md)—but it is destructive and executes after three weeks of cleanroom labor and reagent burn. Live-cell computer vision operates upstream and non-destructively on Days 0–12, supplying the real-time operational backbone for a fail-fast manufacturing paradigm [[22]](references.md) and enabling in-run chemical rescue well before Day 16 harvest."

### 6. Regulatory / QA Evaluator
> **Objection:** *"Would the FDA actually permit a deep learning vision model to adjust CHIR99021 dosing or reject a clinical Parkinson's cell therapy batch?"*

**Defense:**
> "Not as an autonomous, self-updating black box—FDA underscored that in its April 2026 cGMP Warning Letter under 21 CFR 211.22(c), confirming that Quality Unit review cannot be delegated to AI [[147]](references.md). Instead, we follow FDA's January 2025 Draft AI Credibility Guidance [[142]](references.md) and the 2026 FDA–EMA Guiding Principles [[146]](references.md) via staged Context of Use: start with a frozen, low-risk advisory COU where the model flags early morphological drift and an authorized human Quality Unit specialist reviews the Grad-CAM evidence and approves any action under formal change control [[147]](references.md). Only after prospective multi-donor credibility validation—and early engagement with FDA's Emerging Technology Program—would you graduate toward bounded closed-loop process control [[149]](references.md)."
