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
