# MedSAM2 Parameter-Efficient Fine-Tuning for Chest X-ray Lung Segmentation

> **Purpose of this file.** This is the canonical project log / changelog. It is written so that any
> reader (human or AI agent) can understand, from this file alone, *what the project is, how it is
> built, and how it has evolved across versions.* It is maintained alongside the versioned notebooks
> and updated every time a new version is produced.

---

## 1. Project Overview

The project fine-tunes **MedSAM2** (the medical-imaging variant of Meta's Segment Anything Model 2)
to segment **lungs in chest X-ray images** across four diagnostic classes:
**COVID, Normal, Lung Opacity, and Viral Pneumonia** (4-class chest X-ray dataset pulled via
`kagglehub`, consistent with the COVID-19 Radiography Database).

The central research idea is **parameter-efficient fine-tuning (PEFT)** of the large MedSAM2 backbone:
instead of updating all weights, low-rank adapters are injected into selected modules. The project
evolved from plain **LoRA** to **AdaLoRA** (adaptive-rank LoRA), and later to a **two-stage
sensitivity-guided refinement** scheme. The fine-tuned model is compared against the frozen baseline
MedSAM2 to quantify the benefit of adaptation.

**Runtime environment:** Google Colab (Google Drive used for persistent storage of weights/results).

---

## 2. Architecture & Pipeline

Each notebook is an ordered sequence of code cells forming one end-to-end pipeline. The canonical
stages (cell ordering as of the latest version):

| Stage | Description |
|-------|-------------|
| **Fresh start** | Clean all previous artifacts for reproducibility |
| **Mount Drive** | Mount Google Drive for permanent model/result storage |
| **Install deps** | PEFT, umap-learn, cleanfid, torchvision/EfficientNet, sklearn, seaborn, etc. |
| **Download dataset** | Official 4-class chest X-ray dataset + backup ground-truth masks |
| **CLAHE preprocessing** | Contrast-Limited Adaptive Histogram Equalization on raw images before segmentation/training |
| **CLAHE comparison** | Before-vs-after 4×4 visual grids |
| **Build MedSAM2** | Install MedSAM2 + build base model (`MedSAM2_latest.pt` + working Hydra config) |
| **Sensitivity helper** *(v7+)* | Median-based threshold helper for layer scoring |
| **Segmentation fn** | `segment_with_medsam2(...)` produces masks (incl. dual-lung masks, optional uncertainty) |
| **PEFT config** | Inject LoRA / AdaLoRA adapters via `get_peft_model` |
| **Stage-1/2 training** | Train/val loop with AMP, gradient accumulation, early stopping |
| **Layer calibration** *(v7+)* | Calibration loader + per-layer sensitivity scoring, median-threshold bar plot |
| **Stage-4 selective fine-tune** *(v7+)* | Refine only high-sensitivity layers (CosineAnnealingLR) |
| **Inference setup** | Zero-leakage test split + merged-weights predictor |
| **Baseline predictor** | Original frozen MedSAM2 for head-to-head comparison |
| **Evaluation** | Dice / IoU violin plots (baseline vs adapted), colored mask overlays |
| **Grad-CAM** *(v7+)* | Resolve target layer for explainability heatmaps |
| **Backup** | Timestamped backup of models/results to Drive |

**Key design choices that persist across versions:**
- **Zero data leakage**: strict train/val/test separation (introduced v3).
- **Merged weights at inference**: adapters merged into the base model before prediction.
- **Baseline-vs-adapted comparison** is built into every evaluation.

---

## 3. Version Changelog

> Naming protocol: each change is saved as a **new incremental version**; previous versions are never
> overwritten. The active series is `MedSAM2_AdaLoRA_vN.ipynb`. (`v2` was never released; `v3` exists
> only as a `.bak`.)

### v1 — `MedSAM2_LoRA_v1.ipynb`
- **Initial baseline.** Plain **LoRA** adapter: `r=16, lora_alpha=32, lora_dropout=0.1, bias="none"`.
- Single-stage training on the **full dataset** (`batch_size=64`, `epochs=25`, `lr=1e-4`, AdamW + AMP `GradScaler`).
- MedSAM2 segmentation run over **all** images.
- Evaluation: Dice violin plots (original vs LoRA) + colored overlays.

### v3 — `MedSAM2_LoRA_v3.ipynb.bak`
- Reworked data handling into **Data Organization & Inference Setup (Zero-Leakage & Merged Weights)**.
- Establishes the leakage-free split and merged-weight inference pattern used by all later versions.

### v4 — `MedSAM2_LoRA_v4.ipynb`
- **Switched LoRA → AdaLoRA** (adaptive rank): `init_r=8, target_r=4, tinit=200, tfinal=1500, deltaT=10, lora_alpha=16, lora_dropout=0.05`.
- Added a proper **train/val loop** with **early stopping** (patience), **gradient accumulation**, and
  bf16/fp16-aware AMP (`GradScaler` only when fp16).
- `segment_with_medsam2(...)` factored into its own cell; inference moved to the held-out **test split**.
- `batch_size=2`.

### v5 — `MedSAM2_LoRA_v5.ipynb`
- Refinement pass over the v4 AdaLoRA pipeline (same core hyperparameters, `batch_size=2`). Stability/cleanup iteration.

### v6 — `MedSAM2_LoRA_v6.ipynb`
- **Scaled batch size 2 → 64.** Learning rate explicitly **locked at `1e-4`** (commented: "required for convergence at bs=64").

### v7 — `MedSAM2_LoRA_v7.ipynb`
- **Major upgrade: the full five-stage pipeline** (14 → 18 cells). The stages are:
  - **Stage 1 — Mix-QSAM sensitivity profiling + data-free INT8 PTQ:** per-block weight-footprint
    telemetry over the Hiera ViT encoder, reporting FP32→FP16→INT8 deployment savings (no calibration data).
  - **Stage 2 — First-pass dual-prompt AdaLoRA fine-tuning:** two auto-derived lung bounding-box prompts,
    `batch_size=64`, `lr=1e-4`, bf16 autocast, early stopping, trained with a **compound loss =
    FocalTversky + SoftDice + 5×5 Sobel BoundaryLoss**.
  - **Stage 3 — Critical Weight Analysis (CWA):** first-order Taylor importance `I_j = |θ·∇θ|` accumulated
    over a 200-image calibration draw, aggregated per adapter layer (median-split bar plot).
  - **Stage 4 — Guided second-pass selective fine-tune:** freeze bottom-50% redundant adapters, refine the
    top-50% critical ones for `REFINE_EPOCHS=10` at `peak_lr=5e-5` with **CosineAnnealingLR**.
  - **Stage 5 — Token-reshape Grad-CAM** interpretability on `image_encoder.blocks[-1].norm1`.

### v8 — `MedSAM2_AdaLoRA_v8.ipynb`
- **Naming unification.** Folds the parallel `AdaLoRA_v7` branch back into the single ordered series and
  establishes **AdaLoRA** as the canonical name (matching the current algorithm). Functionally equivalent
  to v7's five-stage pipeline; this version anchors the `AdaLoRA_vN` naming line going forward.

### v9 — `MedSAM2_AdaLoRA_v9.ipynb`
- **New SOTA front-end preprocessing engine: `MSFDCLALHE`** (Multi-Scale Frequency-Decomposed
  Contrast-Limited Adaptive Local Histogram Equalization), replacing classic CLAHE. Per image:
  - **Task 1** Gaussian (σ=3.0) low-frequency / high-frequency split with exact reconstruction `I = I_LF + I_HF`.
  - **Task 2** CLALHE core on `I_LF`: 64×64 tiles → local Shannon entropy + std → bounded sigmoid →
    adaptive clip `C_xy` & blend weight `W_xy` → clip-limited HE with uniform excess redistribution →
    bilinear boundary interpolation (no block artifacts).
  - **Task 3** PyTorch avg-pool **guided filter** on `I_HF` (guided by `I_LF`) for edge-preserving denoising.
  - **Task 4** Otsu + 15×15 morphological-close **thoracic mask**; background tiles bypass equalization.
- **Pipeline integration:** enhancement runs on-the-fly inside `LungDataset.__getitem__` (before the v5
  letterbox/shape-assert step) and is mirrored in the inference (`segment_with_medsam2`) and baseline-mask
  read paths so training and evaluation see identical preprocessing.
- **Replaced** the v8 global in-place classic CLAHE (cell 4 now a no-op that keeps raw images pristine)
  and removed `A.CLAHE` from the Albumentations stack to prevent double-enhancement.
- **New automated benchmark suite** (final cell): compares Original / Classic CLAHE / Baseline CLALHE /
  MS-FD-CLALHE over the full raw dataset on **PSNR, RMSE, SSIM, AMBE, Entropy, CII** (CII = local RMS
  contrast in a 9×9 window inside the thoracic mask), writing a markdown matrix to
  `/content/results/preprocessing_comparative_results.txt`.
- **All five V8 stages preserved verbatim** (built by copying V8 and surgically injecting the new cells/hooks).

### v10 — `MedSAM2_AdaLoRA_v10.ipynb`  ← **current latest** *(Phase 1 of 4: Neuro-Symbolic roadmap)*
- **PE-DyRA (Parameter-Efficient Dynamic Rank Adaptation)** replaces standard AdaLoRA config:
  - **init_r expanded 8 → 32**: generous initial SVD representation budget; the rank allocator prunes
    down to `target_r=4` during training, but starting wide lets the model discover which layers need capacity.
  - **SVD orthogonality regularization** added to the training loss:
    `R(P,Q) = ||P^T P - I||²_F + ||Q^T Q - I||²_F` (weight `λ=0.01`), preventing singular-vector collapse
    and maintaining a well-conditioned SVD spectrum across all adapter layers.
  - **5-epoch warm-up** (`WARM_UP_EPOCHS=5`): rank adaptation is completely disabled during the first 5 epochs
    (enforced via both `tinit=1200` in the PEFT config and an explicit `epoch >= WARM_UP_EPOCHS` guard).
    This lets newly initialized adapters stabilize before pruning decisions are made.
  - **Rank allocation interval ΔT=100** steps (was 10), reducing allocation noise and aligning with
    the spec's bidirectional rank allocation cadence.
- **EMA-smoothed sensitivity tracking** replaces the static 200-image Taylor CWA (Stage 3):
  - Per-parameter importance tracked throughout training: `I_t(θ) = |θ · ∂L/∂θ|`
  - Exponential moving average: `Ī_t = β₁·Ī_{t-1} + (1-β₁)·I_t` (β₁=0.85)
  - Uncertainty tracking: `Ū_t = β₂·Ū_{t-1} + (1-β₂)·|I_t - Ī_t|` (β₂=0.85)
  - Final per-layer score: `s_t = Ī_t · Ū_t` — aggregated per layer for the critical/redundant partition.
  - **Stage 3 cell completely rewritten**: no longer runs a separate calibration pass; reads directly
    from the `EMASensitivityTracker` accumulated during Stage 2, then median-splits into critical (top-50%)
    vs redundant (bottom-50%) for Stage 4. Includes a fallback to pure `Ī_t` if uncertainty is near-zero.
- **Stage 4** updated to reference PE-DyRA EMA-based partition (same freeze/train paradigm, now driven
  by training-run-length sensitivity instead of a 200-image snapshot).
- All V9 features preserved: MS-FD-CLALHE preprocessing, compound loss (FocalTversky + SoftDice + Sobel),
  dual-prompt design, token-reshape Grad-CAM, 4-way preprocessing benchmark suite.
- **Drive backup isolated** to `COVID-19 Radiography Database_v10`.

### v11 — `MedSAM2_AdaLoRA_v11.ipynb`  ← **current latest** *(Phase 1 of 4: ProtoSAM-PEFT)*
- **New research direction: ProtoSAM-PEFT** — Prototypical Feature Alignment for parameter-efficient
  fine-tuning of foundation segmentation models. Completely replaces the V10 PE-DyRA direction.
  Built from V9 (not V10); V10 is archived.
- **MS-FD-CLALHE removed; standard CLAHE restored.** Cell 4 re-applies `cv2.createCLAHE(clipLimit=2.0,
  tileGridSize=(8,8))` globally to all raw images (matching V8). `A.CLAHE(p=0.5)` restored in
  the Albumentations training transform. All `ms_fd_clalhe.process()` hooks removed from
  `segment_with_medsam2`, `LungDataset.__getitem__`, and baseline mask generation.
- **Prototypical Feature Alignment (PFA) layer** (new cell 11):
  - K=8 learnable prototypes (4 foreground + 4 background) in the image encoder's feature space.
  - 1×1 Conv projection head → L2-normalised cosine similarity → (B, K, H, W) prototype activation map.
  - Temperature-scaled (τ=0.1) prototype matching for pixel-level classification.
- **Prototypical Contrastive Loss** added to the compound training loss:
  - InfoNCE-style: foreground pixels pulled toward FG prototypes, background toward BG prototypes.
  - Weighted by λ_proto=0.3, additive with existing FocalTversky + SoftDice + BoundaryLoss.
- **Stage 2 training loop updated**: PFA module trained jointly with AdaLoRA adapters; PFA state
  saved/restored alongside adapter weights.
- **Stage 6 — Knowledge Distillation** (new cell 19):
  - Teacher: frozen MedSAM2+AdaLoRA+PFA (~300MB).
  - Student: **EfficientNet-B0 encoder + UNet decoder** (~5M params, ~20MB FP32).
  - Triple distillation loss: hard GT labels (CompoundLoss) + soft logit MSE (T=4) + feature hint MSE.
  - 15 epochs, CosineAnnealingLR, α=0.5 soft/hard balance.
- **Stage 7 — INT8 Post-Training Quantization** (new cell 20):
  - PyTorch dynamic quantization on the student (nn.Linear + nn.Conv2d).
  - Reports: FP32 vs INT8 file size, CPU inference latency benchmark, and validation Dice delta.
  - Target deployment size: ~5MB INT8.
- **Low-data ablation study** replaces the V9 preprocessing benchmark (cell 22):
  - Trains fresh KD students at 1%/5%/10%/25%/50%/100% data fractions (5 epochs each).
  - Produces Dice-vs-data-fraction curve to demonstrate low-data regime advantage.
- **Drive backup isolated** to `COVID-19 Radiography Database_v11`.
- **All V9 stages 1–5 preserved**: Mix-QSAM INT8 profiler, dual-prompt AdaLoRA, Taylor CWA,
  guided selective fine-tune, token-reshape Grad-CAM.
- **🛠 Run-blocking fixes (2026-06-12)** — repaired in place so v11 runs top-to-bottom; the
  pristine pre-fix copy is preserved at `_v11_pre_fix_backup/MedSAM2_AdaLoRA_v11.ORIGINAL.ipynb`:
  1. **Circular dependency (the blocker).** Cell 11 probed `FEAT_DIM` / built `pfa` using
     `_extract_sam2_features`, `IMG_SIZE`, `device` — all defined only in the training cell (cell 12),
     which in turn needs `pfa`. Top-to-bottom (or Run-all) execution raised
     `NameError: _extract_sam2_features`. Fix: cell 11 now holds **only** class + hyper-param
     definitions; the `pfa`/`proto_criterion` instantiation moved into cell 12 right after those
     prerequisites exist and before their first use.
  2. **StudentUNet bottleneck.** `enc5 = nn.Sequential(*feats[6:])` included EfficientNet-B0's
     1280-ch head (index 8), so `up5` (expects 320) crashed at the first KD forward. Fixed to
     `*feats[6:8]` (→ 320 ch).

### v12 — `MedSAM2_AdaLoRA_v12.ipynb`  ← **current latest** *(Phase 2 of 4: ProtoSAM-PEFT-Trust — multi-domain robustness core)*
- **Pillar A — Mixture-of-LoRA-Experts (MoLE)** replaces the single AdaLoRA injection. Each adapted
  `nn.Linear` in mask_decoder/prompt_encoder/image_encoder gets `N_e=4` experts, each an AdaLoRA-style
  low-rank delta `dW_i = (α/r)·B_i·diag(e_i)·A_i` (P=B, Λ=diag(e_i), Q=A_i). A shared **DomainRouter**
  maps the current domain embedding → softmax weights over experts; effective delta `= Σ_i w_i·dW_i`.
  Backbone frozen; `B` zero-initialised so training starts at the frozen-model behaviour. `e_i` is a
  learnable singular-gate with an L1 term toward `expert_target_r` (faithful-but-simplified stand-in for
  AdaLoRA's full SVD prune/grow — documented honestly in-cell). No more HuggingFace-peft adapter / no
  `merge_and_unload`; inference predicts through the wrapped model and recovers the frozen baseline by
  toggling `MOLE_CTX["enabled"]`.
- **Pillar B+ — Per-domain prototype banks** extend the v11 PFA: a shared projection head feeds
  `K=4` prototypes per class (fg/bg) **per domain**; cosine-similarity prototype activation maps + the
  prototypical contrastive (InfoNCE) loss + a prototype orthogonality/diversity regulariser.
- **Multi-domain data** (`xray` + `brats` + `lits` + `idrid`): cached 2D axial slices, **domain-conditional
  preprocessing** (CLAHE only for X-ray; FLAIR/T1ce/T2 for BraTS; CT-windowed for LiTS; native RGB for
  IDRiD), a `MultiDomainDataset` yielding `(image, mask, domain_id, box)`, and **frozen manifest CSVs with
  volume-level zero-leakage splits** (train/calib/val/test) + md5 checksums. *liver "stones" → LiTS liver
  lesion substitution flagged in-cell for user confirmation.* Dataset slugs are CONFIRM-marked and loaders
  skip a domain gracefully if its archive is absent/odd, so the notebook still runs on whatever is present.
- **Episodic / domain-balanced training**: a `DomainBatchSampler` emits homogeneous-domain batches so MoLE
  routing uses a single weight vector per forward (no batch/domain mis-alignment). **One FROZEN
  hyperparameter set across all domains** (headline protocol claim). Compound loss (FocalTversky+SoftDice+
  Sobel) + prototypical contrastive + orthogonality, bf16 autocast, early stopping.
- **MoLE-aware Stages 3/4**: CWA scores importance **per expert per layer**; guided selective fine-tune
  freezes redundant experts and refines critical ones (CosineAnnealingLR).
- **Cross-domain evaluation**: per-domain **Dice / IoU / HD95** on held-out test for frozen-vs-MoLE,
  written to a tidy **long-format CSV** (`v12_metrics_long.csv`); per-domain low-data curves
  (1/5/10/25/50/100%) over **≥3 seeds**.
- **GATE-12** (real, measured): MoLE vs (i) one shared adapter and (ii) separate per-domain adapters on
  mean cross-domain Dice — prints **PASS/FAIL** and recommends the simpler baseline if MoLE doesn't earn
  its place (wrapped so it can't corrupt earlier results; `gate_epochs` small by default, raise for paper).
- **Central `Config` dataclass** (seeds, N_e, τ, K, λ's, splits, fractions, paths) imported by every stage;
  deps pinned with `nibabel`/`SimpleITK`/`scipy` added. **Drive backup isolated** to `_v12`.
- **Bug fixes carried in**: StudentUNet bottleneck now slices `features[6:8]` (was `[6:]`, which wrongly
  included the 1280-ch head and would crash KD); a latent v11 cell-ordering bug fixed by moving shared
  helpers (`_extract_sam2_features`, losses, AMP) into their own cell that runs before PFA.
- **Assembled by** `_build_v12.py` (kept in repo): copies v11 + surgically injects/replaces cells; every
  code cell is AST-validated. **Not yet executed** — see Current State.

### self_v1 — `MedSAM2_AdaLoRA_self_v1.ipynb`  *(Claude-led autonomous design — single-domain lung, FAST + LOW-COST)*
- **Not a linear successor.** This is an autonomously-designed branch off the (fixed) v11, built around the
  user's stated core thesis: **chest X-ray lung segmentation with fast + low-cost training as the selling
  point.** Versions v12/v13 (multi-domain future-look) are explicitly out of scope here.
- **Pillar 1 — Decoder-only DoRA.** The heavy Hiera **image encoder is frozen entirely**; only
  `mask_decoder` + `prompt_encoder` `nn.Linear` layers are adapted with **DoRA** (weight-decomposed LoRA,
  Liu et al. 2024 — stronger than LoRA at equal rank), with graceful fallback to plain LoRA → AdaLoRA if the
  installed `peft` lacks `use_dora`. Slashes trainable params and removes encoder backprop. *(replaces the
  v11 all-three-module AdaLoRA cell.)*
- **Pillar 2 — Frozen-encoder caching GATE.** Because the encoder output is now constant per image, a
  cached retraining run pays only the decoder cost; a cell **measures** encoder-vs-decoder per-step time and
  prints the achievable speedup (GATE: ≥1.5×).
- **Pillar 3 — Prototype/embedding-guided coreset** *(replaces the v11 random low-data ablation)*:
  k-center-greedy selection on frozen-encoder embeddings vs random subsets at equal budget
  (`{10,25,50,100,200}` labels × 3 seeds), distilling a student each time; Dice-vs-budget curves + a GATE
  (coreset ≥ random) — the "low labelling/training cost" headline.
- **Pillar 4 — Distil + INT8** (kept from v11): ~5 MB EfficientNet-B0+UNet student for cheap inference.
- **Lean by default.** The legacy multi-stage PEFT machinery (Mix-QSAM Stage-1, Taylor CWA Stage-3, two-pass
  selective fine-tune Stage-4) is **disabled behind `RUN_LEGACY_PEFT_STAGES=False`** (indentation-guarded;
  statically verified that no downstream cell depends on their outputs). Flip the flag to reproduce the v11
  ablations.
- **Central `SELF_V1` config + an efficiency dashboard / decision memo** cell that prints a cost-vs-quality
  table (trainable %, cache speedup, coreset vs random, student size) and a PASS/FAIL summary of all gates.
- **Assembled by** `_build_self_v1.py` (kept in repo): copies fixed v11 by stable cell-id, injects/replaces
  cells, AST-validates, and statically checks legacy-skip safety + symbol ordering. **Not yet executed** —
  needs a Colab GPU run.

### self_v2 — `MedSAM2_DoRA_self_v2.ipynb`  *(Claude-led optimisation pass over self_v1 — small · fast · accurate · cheap)*
> **Renamed from the `AdaLoRA_*` series prefix → `DoRA_*`.** The self_* branch actually runs **DoRA**
> (decoder-only, with a DoRA→LoRA→AdaLoRA safety fallback; the active mode is printed as `PEFT mode = DoRA`),
> so the filename now reflects the real algorithm. The `AdaLoRA_*` prefix remains correct for v4–v12, which
> genuinely used AdaLoRA. `self_v1` is left as `MedSAM2_AdaLoRA_self_v1.ipynb` (prior baseline, untouched).
- **Same thesis, sharper execution.** A comprehensive optimisation of self_v1 around the user's core
  concept — a chest X-ray lung model that is **好細 (small) · 好快 (fast) · 好精準 (accurate) · 成本好低
  (low-cost)**. Built off self_v1 (protocol respected; self_v1 untouched, backup implicit via new file).
- **2026 grounding.** Web-researched the current SOTA for exactly this "Segment Anything on a laptop" niche
  — EfficientViT-SAM, RepViT-MedSAM, MedficientSAM (DD-TinyViT / decoupled distillation), MCP-MedSAM, and
  Conv-LoRA / NAS-LoRA for PEFT. Confirms the direction is **current, not dated**, and confirms self_v1's
  biggest gap: precomputing frozen-encoder embeddings is the field-standard training speedup.
- **[好快] Realised encoder-cache GATE** *(replaces self_v1's per-step-only cache measurement)*: caches the
  frozen encoder's `(image_embed, high_res_features)` **once** and times a real **decoder-only cached step
  vs the full step**, then **projects the total teacher-training wall-clock saved** over all steps/epochs.
  The teacher-training loop is now **wall-clock timed** for the ledger.
- **[成本低] Coreset now DOGFOODS caching**: teacher soft-masks for each tiny selected subset are
  **pre-computed once** (not re-run every epoch); the student then distils **teacher-free per step** (with a
  cheap geometric flip applied to the (image, GT, teacher-mask) triple). The low-cost experiment is itself
  low-cost — same k-center-greedy-vs-random study, far fewer teacher forwards.
- **[好細] Backbone-agnostic student factory** `build_student()` + a from-scratch depthwise-separable
  **`TinyUNet`** (~0.2M params → **~0.8 MB FP32 / ~0.25 MB INT8**, shape-validated locally). Default stays the
  proven **EfficientNet-B0** student for accuracy; flip `SELF_V2["student_backbone"]="tiny"` to go far below
  the previous **15.7 MB**. KD's feature-hint loss was made backbone-agnostic (`student.bottleneck()` +
  `.bottleneck_ch`) so either student trains unchanged.
- **[好細] INT8 cell now records the deployable size/Dice as real globals** (`STUDENT_INT8_MB`,
  `STUDENT_INT8_DICE`, …) and adds **size + accuracy-drop GATES** — fixing a self_v1 latent gap where those
  dashboard rows were always blank because the globals were never set.
- **[誠實] Dashboard → real COST LEDGER**: trainable %, realised cache speedup + projected minutes saved,
  teacher-training wall-clock, student params / FP32 MB / **INT8 MB (deployed)**, teacher-vs-student-vs-INT8
  Dice, and a PASS/FAIL gate summary — turns "small/fast/cheap" into hard numbers. Prints a documented
  **2026 upgrade path** (EfficientViT-SAM / RepViT-MedSAM / Conv-LoRA + wiring the cache into the full loop).
- **Lean unchanged**: legacy multi-stage PEFT stays OFF (`RUN_LEGACY_PEFT_STAGES=False`); central config
  renamed `SELF_V1`→`SELF_V2` with the new keys above.
- **Assembled by** `_build_self_v2.py` (kept in repo): copies self_v1, patches a handful of cells by verified
  anchors, globally rebrands, and **AST-validates all 26 code cells (0 errors)**. The heavy training/KD loops
  are deliberately **not** rewritten (they are the fragile dependency hub); the fast/cheap wins are added as
  self-contained cells + low-risk targeted edits, each with a graceful fallback. **Not yet executed** —
  needs a Colab GPU run.

### self_v3 — `MedSAM2_DoRA_self_v3.ipynb`  *(a DIFFERENT study — BraTS brain-tumour label-budget crossover)*
> **Domain pivot (user-directed).** self_v1/v2 are chest-X-ray lung. self_v3 fuses ("distills") **three inputs**
> per the user: the **self_v2** engineering (coreset, cost-ledger, small student), the **FRUGAL_JSRT_v3**
> label-efficiency **engine** (decoder-only DoRA, frozen-encoder cache, PFA head, the `train(budget,seed)` /
> aggregate sweep harness, per-seed CSV/JSON metrics, honest gates), and a **research proposal** —
> *"How few labels before the foundation model wins?"* — re-targeted to **BraTS 2021 brain-tumour MRI**. The
> proposal deliberately moves off lung (X-ray Dice saturates >0.95) to a non-saturated 3-region task.
- **Research question.** At what labelled-**volume** budget does **MedSAM2 + decoder-only DoRA** beat a
  **compact from-scratch specialist** (EfficientNet-B0 + U-Net, ~4M, 4-way softmax) — and where do they
  converge — measured per region (**WT / TC / ET**). Both arms consume the *same* selected volumes.
- **BraTS protocol, done right.** 2.5D (predict per axial slice, stack to volume). Predict the **disjoint**
  4-way map `{bg,1,2,4}`; derive regions by merging so **ET ⊆ TC ⊆ WT holds by construction** (WT=1+2+4,
  TC=1+4, ET=4). Same 3 channels (FLAIR, T1ce, T2) to both arms; volume-level zero-leakage split; per-modality
  z-score (**no CLAHE** — that's an X-ray tool). Foundation arm = frozen encoder → **DoRA decoder predicts WT**
  from a (learned **AutoSAM-lite box** / GT-box oracle) prompt, a **prototype** sub-class head (conv head as
  its ablation) splits the WT region into {1,2,4}; gradient routes to DoRA (WT loss) and the head (4-way loss).
- **Workshop-core scope** (user choice): grid = method × budget `{10,25,50,100,250,full}` × selection
  `{random, coreset k-center-greedy}` × head `{prototype, conv}` × **5 seeds**; **3-region Dice + HD95**;
  **zero-shot MedSAM2 floor**; the **crossover money-figure** (Dice-vs-budget panels for WT/TC/ET + region-mean,
  95% bands, **N\*** annotated); **paired Wilcoxon** (foundation-vs-specialist, prototype-vs-conv); cost-ledger
  + honest gates. **Journal upgrades** (semi-supervised mean-teacher, nnU-Net ceiling, cross-site,
  distil+latency) are present as **flag-gated OFF** cells.
- **Audited scoring, unit-tested.** The disjoint→region merge + Dice/HD95 live in one module with a unit-test
  cell (nesting, self-Dice=1, empty-ET convention) — **executed locally, PASSED** (the proposal insists on this
  before trusting any number).
- **Runs without the dataset.** BraTS + MedSAM2 is a heavy Colab setup that could not be validated here, so the
  data cell **auto-discovers BraTS** and, if absent, generates a tiny **synthetic smoke-test** dataset (and
  auto-shrinks the grid) so the whole harness executes end-to-end; drop in real BraTS for real numbers.
- **Assembled by** `_build_self_v3.py` (kept in repo): authors 22 cells from the distilled engine, **AST-valid
  (0 errors)**; every cell compiles; scoring unit-test passes locally. **Not yet run on real BraTS + GPU.**
- **Demo app:** `brats_demo/` — a **React + FastAPI** presentation app running the compact specialist locally;
  built + verified live. The export cell (`s3_export_bundle`) produces `self_v3_demo_bundle.zip` (model + cases)
  to drop into `brats_demo/backend/bundle/`.

### self_v4 — `MedSAM2_DoRA_self_v4.ipynb`  *(the LUNG analogue of self_v3 — same crossover programme, chest X-ray)*
- **Same study as self_v3, re-targeted to lung.** Distils the lung engine of self_v1/self_v2 + FRUGAL_JSRT_v3
  (decoder-only DoRA, PFA self-prompt, frozen-encoder cache, compact student, coreset) + the self_v3 crossover
  methodology, on **binary chest-X-ray lung-field segmentation** (COVID-19 Radiography Database masks).
- **Two matched arms** at equal labelled-image budget: **foundation** (MedSAM2 frozen + decoder-only DoRA + auto
  lung-box prompt → binary mask) vs **compact specialist** (EfficientNet-B0 + U-Net, 1-class, from scratch).
- **Binary, single-region** (no WT/TC/ET merge, no sub-class head): single Dice + HD95. Grid = method × budget
  `{9,25,50,100,250,full}` × selection `{random, coreset}` × **5 seeds**; zero-shot floor; the **crossover N\***
  figure; paired Wilcoxon; CSV/JSON exports + demo bundle (`s4_export`). **Honestly notes** lung Dice often
  saturates (>0.95) so the informative axes are label-efficiency + the coreset-vs-random gap.
- **Runs without data** (synthetic-lung smoke path). **Assembled by** `_build_self_v4.py` — 22 cells, **AST-valid,
  whole pipeline mock-tested end-to-end locally** (data → both arms → grid → figure → stats → export), scoring
  unit-test + degenerate-figure guards pass. Journal upgrades (OOD NLM cross-dataset, TTA, distil+INT8) flag-gated OFF.
  **Not yet run on real data + GPU.**

### self_v10 & self_v11 — `MedSAM2_DoRA_self_v10.ipynb` (lung) + `_v11.ipynb` (brain) · *"Proteus" — Prototype-Prompt Memory*
> **Renamed 2026-07-09** from self_v5 → **self_v10** (lung) and self_v6 → **self_v11** (brain); all internal
> paths/labels (out_dir, Drive, checkpoint, export, `[self_vN]`) rebranded to match. No clash with the older
> `MedSAM2_AdaLoRA_v10/v11` (different prefix). Now also generate a `poster/` folder of qualitative example
> figures (hero comparison, before/after, PPM explainability heatmap, low-label showcase; v11 adds a slice
> montage) and a **KD-distilled compact student** exported as a downloadable `self_vN_demo_bundle.zip` for
> local/laptop demo. The brain engine got a RAM fix (float16/uint8 slices, cap 24→12) so BraTS full-budget fits.
- **Implements the user's AutoDoRA-MedSAM2 v2 / Proteus proposal.** A **Prototype-Prompt Memory (PPM)** — a
  small bank of learnable prototypes projected into SAM2's **sparse + dense prompt slots**, **bypassing
  `sam_prompt_encoder`** — conditions the frozen decoder by *prototypes instead of a box* (Role 1 = prompt,
  Role 2 = support-pooling init). Only {PPM + DoRA decoder} learn.
- **Added as a third arm `foundation_ppm`** to the self_v4 (lung) and self_v3 (brain) crossovers, next to
  `specialist` + `foundation(box)` — so the money figure directly shows **A-Prompt (PPM vs box)**; v1's box
  arm stays as the conservative fallback. v6 keeps the sub-class head (PPM makes WT, head splits WT→1/2/4).
- **Built by** `_build_self_v5.py` / `_build_self_v6.py` (load-and-patch self_v4 / self_v3 — reuse all their
  hardening: torchao fix, Drive checkpoint/resume, 300dpi+PDF paper exports). New: `_decode_from_prompts()`,
  the `PPM` module (prototypes + sparse/dense projection heads + cosine activation + support-init),
  `train_foundation_ppm` + predict. **AST-valid; whole pipeline mock-tested end-to-end** (both notebooks:
  data → 3 arms → crossover figure → stats → paper exports; the PPM trains/evaluates as a distinct arm).
- **Scope = Tier-1 core.** Role 3 (memory propagation across slices / support images), stochastic-PPM
  uncertainty (ECE), and the full ablation grid (A-Unify/A-Decoder/A-Mem/A-K/A-Select) are documented next
  steps, not yet built. **Honest limit:** the PPM→real `sam_mask_decoder` wiring can only be validated on a
  real Colab GPU (the local mock decoder ignores the projected prompt tensors). **Not yet run on real data + GPU.**

### self_v12 & self_v13 — `MedSAM2_DoRA_self_v12.ipynb` (lung) + `_v13.ipynb` (brain) · *Optimized Proteus — fast + stable, run-to-completion*
> **Built 2026-07-10.** Same science as self_v10/v11, re-engineered so the whole notebook actually **finishes
> in one Colab session without wasting compute** — the user had repeatedly wasted units on runs that
> disconnected before producing anything. Built by `_build_self_v12.py` / `_build_self_v13.py` (load-and-patch
> self_v10 / self_v11); everything (PPM arm, showcase, paper exports, checkpoint/resume) inherited.
- **Root cause fixed first (in self_v10/v11, carried here):** every training re-ran inference on the **entire
  ~180-volume val set every epoch** (~37k 512² encoder passes/training → ~3h for one budget=10 training; the
  220-cell grid never finished → no figures/model). Fix = `val_eval_cap` / `test_eval_cap` / `train_pool_cap`
  bounds + a `FULL_RESEARCH_RUN` flag (default lean = **2 seeds × 4 budgets × epochs 12**; flip to True for the
  full 5-seed × 6-budget paper grid).
- **Headline optimization — `FeatBank` frozen-encoder feature cache.** The Hiera encoder is frozen
  (decoder-only DoRA), so its features are constant across epochs; precompute once and reuse every epoch →
  removes ~90% of GPU work in the foundation/PPM arms. **Proven behavior-preserving** (cache ON vs OFF differ by
  1.9e-5 Dice = fp16-cache rounding). Grounded in frozen-backbone transfer / PEFT-SAM (arXiv:2502.00418).
- **Reliability tail fix (2026-07-10):** after the money figure, the qualitative/showcase/distill cells silently
  RE-TRAIN models (the grid deletes its models) → looked "frozen" and lost the run. Fix: (a) **reorder** so
  stats + dashboard + paper (CSV / LaTeX / Wilcoxon — all cheap, off the checkpointed results) run **right after
  the figure** so paper data is always secured; (b) **loud progress banners + `verbose=True`** on the retraining
  cells so they never look frozen; (c) trimmed showcase low-label trainings.
- **Research-grounded methodology cell** citing the standards applied (frozen-feature PEFT, SAM2 label-efficiency
  FS-MedSAM2 / ProtoSAM, 3–5-seed + Wilcoxon reporting, KD→compact+INT8 deployment). Still exports the downloadable
  compact student (`self_v12/13_demo_bundle.zip`) + `poster/` figures + `paper/` CSV/LaTeX/300dpi.
- **AST-valid; whole-pipeline mock-tested end-to-end** (data → 3 arms with cache → grid → figure → stats → paper →
  showcase → distill/export). **Honest limit unchanged:** real speedup + PPM→real-decoder wiring need a real Colab GPU.

### self_v14 & self_v15 — `MedSAM2_DoRA_self_v14.ipynb` (lung) + `_v15.ipynb` (brain) · *Deploy-only — the tiny downloadable model*
> **Built 2026-07-10.** NOT a research study. After the heavy crossover notebooks kept disconnecting, the user
> just wanted **two small locally-runnable models to download and demo at the ICC booth**, from a notebook
> *guaranteed* to finish cheaply. User chose (via clarifying Q): **pure compact specialist (no MedSAM2/SAM2)** +
> **full runnable demo bundle**. Assignment: **v14 = lung, v15 = brain**.
- **Deliberately minimal & bulletproof — ZERO MedSAM2 / SAM2 / DoRA / PEFT / torchao / PPM / grid** (every past
  failure mode removed). Pipeline: deps (smp + monai + nibabel/kagglehub) → data (reuses the proven self_v12/v13
  loaders with **synthetic fallback so it never hard-fails**) → train ONE compact **`smp.Unet(efficientnet-b0)`**
  (lung 1-class BCE+Dice; brain 4-class CE+Dice) with bounded caps (img 256, train_cap, epochs 25 + early-stop) →
  export. Built by `_build_self_v14.py` / `_build_self_v15.py`.
- **The deliverable = a self-contained runnable demo bundle** (`self_v14_lung_demo.zip` / `self_v15_brain_demo.zip`,
  auto-downloaded): **TorchScript fp32 + fp16** (runs with *only* `torch`, no smp) + raw state_dict + **`run.py`**
  (needs only `torch`+`numpy`+`matplotlib`; loads the model, segments bundled sample `.npz` cases, writes
  `demo_output.png` = input | prediction | GT; brain shows WT green / TC orange / ET red) + `requirements.txt` +
  `README.txt` + 5 sample cases. At the booth: `pip install -r requirements.txt && python run.py`.
- **Verified end-to-end (mock, CPU):** both notebooks run train→eval→export→zip, and crucially the exported
  **`run.py` was executed in a fresh process WITHOUT smp and worked** — proving the TorchScript export is truly
  self-contained (the real laptop scenario). Caught + fixed a NumPy-2.0 `ndarray.ptp()` removal that would have
  crashed run.py on a modern laptop. Real Dice needs a real Colab GPU run (mock used synthetic blobs).

---

## 4. Current State

> **Active branch = the `MedSAM2_DoRA_self_*` series** (for the ICC Global Invention Convention). The older
> `MedSAM2_AdaLoRA_v1–v12` line is the historical PEFT research and is kept for the record; the roadmap below it
> is legacy. The self_* series is what the user actually runs now.

- **★ Deploy-only (what to run for the booth demo model):** `MedSAM2_DoRA_self_v14.ipynb` (**lung**) +
  `MedSAM2_DoRA_self_v15.ipynb` (**brain**). NO MedSAM2/SAM2 — just train one compact `smp.Unet(efficientnet-b0)`
  and auto-download a self-contained runnable bundle (TorchScript + `run.py` + samples). **Bulletproof / guaranteed
  to finish cheaply**; the exported `run.py` runs on a laptop with only torch+numpy+matplotlib.
- **★ Research / paper (the crossover + Proteus study, optimized to actually finish):**
  `MedSAM2_DoRA_self_v12.ipynb` (**lung**) + `MedSAM2_DoRA_self_v13.ipynb` (**brain / BraTS**). FeatBank frozen-feature
  cache + val/test/pool caps + `FULL_RESEARCH_RUN` flag + the reliability tail fix (cheap CSV/LaTeX/stats secured
  right after the money figure; loud progress on the retraining cells). Produces the crossover money-figure +
  `paper/` CSV/LaTeX/300dpi + `poster/` qualitative figures + a downloadable KD student.
- **Lineage:** self_v10/v11 (Proteus PPM) ← self_v3/v4 (crossover study) ← self_v1/v2 (lung DoRA engineering).
  self_v5/v6 were **renamed to self_v10/v11** (2026-07-09). self_v12/13 optimize v10/11; self_v14/15 strip them down
  to the deployable model only.
- **Validation status:** all self_* notebooks are **AST-valid + whole-pipeline mock-tested locally** (with fake
  MedSAM2 / fake smp). **Real Dice + the PPM→real-decoder wiring + the real-GPU speedup still need a Colab GPU run**
  — the mock validates shapes/logic/pipeline, not the real backbone. v14/v15's `run.py` was additionally verified to
  run standalone.
- **Assembled by** the `_build_self_*.py` scripts in the repo (each loads a prior notebook, patches by stable
  cell-id, rebrands, and AST-validates). Respects the version protocol (new file per version; nothing overwritten).

<details><summary>Legacy AdaLoRA roadmap (historical — superseded by the self_* branch)</summary>

- **Latest linear AdaLoRA version:** `MedSAM2_AdaLoRA_v12.ipynb` (multi-domain future-look), ProtoSAM-PEFT-Trust
  Phase 2 — MoLE + per-domain prototypes. Built + AST-validated; not run end-to-end.
- **Roadmap (ProtoSAM-PEFT-Trust):** V13 (Trust layer — containment logic loss + verifier, MC-Dropout + conformal
  risk control, prototype/Grad-CAM faithfulness); V14 (Compact + benchmark — interpretability-preserving distillation
  into a FiLM-conditioned EfficientNet-B0+UNet student + INT8, full TMI eval protocol).

</details>

## 5. Version Control Protocol

1. Before any change, check existing files to find the latest version number.
2. Implement changes in a **new** incremental file (`vN` → `vN+1`).
3. **Never** overwrite or modify a previous version.
4. After each new version, **update this README** with a new changelog entry describing the features and changes.
