# Phase 1: audit of the legacy project (summary)

Audit date: 2026-12-07. Read-only; nothing in the legacy project was changed.

## Legacy system

- TensorFlow 2.21 / Keras 3.14, DenseNet-121 (ImageNet) + GAP → BN → Dropout → Dense 512 → BN → Dropout → Dense 14 (sigmoid).
- Dataset: NIH ChestX-ray14, 14 labels, Kaggle 224 px copy upsampled to 320 px.
- Loss: Asymmetric Loss (γ− = 4, γ+ = 1, clip 0.05).
- Training (Colab): Phase 1 head-only 5 epochs, LR 1e-3 (val macro AUROC 0.7686); Phase 2 fine-tuning, LR 1e-5, crashed at epoch 5 of 15 with a Keras 3 optimizer error. Best checkpoint `best_p2.keras`, val macro AUROC 0.7870.
- Explainability: Grad-CAM, plus an MC-dropout saliency "reliability score" and ACCEPT/ABSTAIN gate.
- App: Gradio, 14 probabilities + per-class Grad-CAM, GPU disabled.

## Verified test results (patient-level split, 16,491 images, 4,621 patients)

Recomputed from the Colab `predictions.csv`: macro AUROC 0.7843, micro AUROC 0.8441, macro AUPRC 0.1746. These summary numbers are correct.
The per-class table in the legacy `EXPERIMENT_RESULTS.md` does **not** match the real per-class results (for example Cardiomegaly 0.8028 actual vs 0.8415 reported); the Colab `per_class_metrics.csv` is the correct source.

## Main issues found

1. `src/dataset.py` splits at image level (patient leakage); only the notebooks used the correct patient-level split.
2. Grad-CAM targets `conv5_block16_2_conv`, a 32-channel growth layer, instead of the final 1024-channel feature map. The Colab Grad-CAM verification reported 0 of 6 heatmaps verified.
3. Fine-tuning incomplete (4 of 15 epochs).
4. Horizontal-flip augmentation (questionable for Cardiomegaly).
5. Poorly spread outputs: 90% of test scores between 0.20 and 0.53; no calibration analysis.
6. The "reliability score" measures saliency stability, not correctness.
7. Missing: Grad-CAM++, localization evaluation, calibration, error/subgroup analysis, tests, configs, resumable training, local GPU support.

## Decision

Rebuild in PyTorch with a new dataset and model; archive the legacy code (see `03_phase3_design_and_phase4_migration.md`).
