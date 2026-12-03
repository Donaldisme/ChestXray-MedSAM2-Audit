# Chest X-Ray Medical Imaging Suite — MedSAM2 PEFT, ProtoLung Knowledge Distillation & RAD-DINO Anatomical Auditing

![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%2F%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Dice](https://img.shields.io/badge/ProtoLung%20Test%20Dice-0.983%20(0.993%20Case%200)-brightgreen)
![Compression](https://img.shields.io/badge/Distillation-6.0x%20Smaller%20(25.8%20MB)-1f6feb)
![Latency](https://img.shields.io/badge/Apple%20Silicon%20MPS-79.9%20ms-blueviolet)
![License](https://img.shields.io/badge/license-MIT-blue)

An end-to-end medical computer vision engineering & research suite covering:
1. **Parameter-Efficient Fine-Tuning (PEFT) of MedSAM2** using **LoRA**, **AdaLoRA**, **DoRA**, and **FRUGAL** for chest X-ray lung segmentation (`medsam2-peft/`).
2. **ProtoLung Knowledge Distillation & Local Inference App**: Distilling a 155.8 MB `MedSAM2 + DoRA + PPM` teacher into a compact **6.25M-parameter (25.8 MB) EfficientNet-B0 U-Net** student running locally on Apple Silicon MPS in **79.9 ms** with **0.983 test Dice** (`protolung-demo/`).
3. **RAD-DINO Lightweight Adaptation & Anatomical Auditing**: Evaluating query-pooling readout adaptation (1,536 trainable parameters) on 4,848 ChestDR radiographs with area-normalized Grad-CAM anatomical enrichment ($\rho$) across cardiac and basal pleural reference regions (`anatomical-auditing/`).

---

## Live Demo: ProtoLung Local Chest X-Ray Segmentation (Apple Silicon MPS)

Captured running locally (`protolung-demo/backend/main.py` on M4 Pro `mps/fp16` — zero data leaves the machine):

<p align="center">
  <img src="docs/assets/protolung-live-demo.png" alt="ProtoLung Local Chest X-Ray Lung Segmentation UI" width="880">
</p>

| Model Stage | Architecture | Size / Params | Measured Performance |
| :--- | :--- | :--- | :--- |
| **Teacher Model** | MedSAM2 + DoRA + Pyramid Pooling Module (PPM) | 155.8 MB | High-accuracy lung boundary supervision |
| **Distilled Student (`ProtoLung`)** | EfficientNet-B0 U-Net (TorchScript FP16) | **25.8 MB (6.25M params — 6.0× smaller)** | **0.983 test Dice** (`0.9930` on Case 0) · **79.9 ms** on MPS |
| **ChestDR Classifier Audit** | Frozen RAD-DINO + Query Pooling Readout | **1,536 trainable params** | **0.8689 macro AUROC** · **0.7445 macro AP** (3,869 official test images) |

---

## RAD-DINO Anatomical Auditing Poster & Paper

> **Attribution**: The ChestDR query-pooling and area-normalized Grad-CAM anatomical enrichment ($\rho$) study (`anatomical-auditing/ChestDR_Anatomical_Auditing_Paper.pdf` and poster below) builds on our team's MedSAM2/DoRA/lung-segmentation progression and is authored by **Ethan Cheng-Hou Lam** (Instituto Salesiano, Macau).

- **Full 28-Page Paper**: [anatomical-auditing/ChestDR_Anatomical_Auditing_Paper.pdf](anatomical-auditing/ChestDR_Anatomical_Auditing_Paper.pdf)
- **Research Poster (PDF)**: [anatomical-auditing/ChestDR_Anatomical_Auditing_Poster.pdf](anatomical-auditing/ChestDR_Anatomical_Auditing_Poster.pdf)

<p align="center">
  <img src="anatomical-auditing/assets/rad-dino-audit-poster.png" alt="RAD-DINO Lightweight Adaptation and Anatomical Auditing Poster" width="880">
</p>

---

## Repository Layout

```text
├── medsam2-peft/             # Experimental notebooks: LoRA, AdaLoRA, DoRA, FRUGAL & distillation export
├── protolung-demo/           # Local FastAPI + Web UI for 6.25M distilled lung segmentation student
│   ├── backend/              # FastAPI inference server (MPS / CUDA / CPU)
│   ├── frontend_build/       # Compiled single-page diagnostic viewer
│   └── lung_proteus_export.ipynb  # Teacher -> student distillation & TorchScript export notebook
├── brats-demo/               # Multi-modal brain MRI specialist viewer prototype
└── anatomical-auditing/      # RAD-DINO ChestDR anatomical enrichment paper & scientific poster
```

> **Note on Model Weights & Datasets**: Large `.ts` / `.pt` checkpoints and `.npz` clinical cases are excluded from git history to keep the repository lightweight. Export the TorchScript student model directly via `protolung-demo/lung_proteus_export.ipynb` and place `model.ts` under `protolung-demo/backend/bundle/`.
