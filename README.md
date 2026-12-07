# Explainable Multi-Label Chest X-Ray Classification (rebuild)

> Research prototype for an academic project. Not a medical device and not a substitute for a radiologist.

Status: **in development**. Nothing below has been trained or evaluated yet; results will be added only after runs complete.

## Scope

- Dataset: VinDr-CXR (PhysioNet, credentialed access)
- Classes (multi-label): Cardiomegaly, Pleural effusion, Lung opacity
- Primary model: ConvNeXt-Tiny; baseline: ResNet50 (PyTorch + timm)
- Explainability: Grad-CAM and Grad-CAM++, evaluated against radiologist bounding boxes
- Evaluation: AUROC/AUPRC with bootstrap CIs, validation-only thresholds, calibration, error and subgroup analysis
- App: Gradio

## Layout

```
configs/        experiment configuration (YAML)
data/           raw/, processed/, splits/ (git-ignored data)
src/            data, models, training, evaluation, explainability, utils
app/            Gradio app
scripts/        command-line entry points
tests/          unit tests
experiments/    per-run logs (git-ignored)
checkpoints/    model weights (git-ignored)
reports/        figures and reports
docs/rebuild/   planning documents (audit, dataset feasibility, design)
legacy/         archived DenseNet-121 / NIH version (also on branch legacy-densenet-nih)
```

## Planning documents

- `docs/rebuild/01_phase1_audit_summary.md`
- `docs/rebuild/02_phase2_dataset_feasibility_summary.md`
- `docs/rebuild/03_phase3_design_and_phase4_migration.md`

Setup, data preparation, training, evaluation and app instructions will be added as each part is implemented and tested.

## Current status (Phase 6, part 1)

Implemented and unit-tested on synthetic data (no VinDr-CXR data used yet, nothing trained):

| Module | Contents |
|---|---|
| `src/models/` | ConvNeXt-Tiny / ResNet50 multi-label classifier (sigmoid outputs), BCE, weighted BCE, focal, asymmetric loss |
| `src/explainability/` | Grad-CAM and Grad-CAM++ on the final feature map, overlays, pointing game, energy inside boxes, IoU, centre-prior baseline |
| `src/evaluation/` | Per-class and macro/micro metrics, bootstrap CIs, paired model comparison, validation-only thresholds, ECE, Brier, temperature scaling |
| `src/data/` | Manifest-based dataset (letterbox, no flips), box mapping, multi-label stratified split |
| `src/training/` | Two-stage fine-tuning, AMP, early stopping, best/last checkpoints, exact resume |

Run the tests: `python -m pytest`
Check the GPU setup: `python scripts/check_env.py --model convnext_tiny --image-size 512 --batch-size 12`
