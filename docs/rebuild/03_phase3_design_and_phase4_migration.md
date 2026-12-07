# Phase 3 technical design and Phase 4 migration plan

Status: design proposal. Nothing implemented, downloaded or trained yet. Numbers marked "estimate" are checked in the Phase 7 sanity run.

Scope decided: **VinDr-CXR, 3 classes: Cardiomegaly, Pleural effusion, Lung opacity.**

## Part A. Phase 3 technical design

### A1. Framework and environment

- **PyTorch + timm** instead of TensorFlow. TF has no native GPU support on Windows since 2.10; PyTorch CUDA wheels run natively on Windows and use the RTX 4060.
- Dependencies, kept small: `torch`, `torchvision`, `timm`, `pydicom` (+ `pylibjpeg` only if some DICOMs are JPEG-compressed), `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `opencv-python`, `pyyaml`, `gradio`, `pytest`, `tqdm`.
- Grad-CAM and Grad-CAM++ are implemented in the project (about 100 lines) instead of pulling in a library, so the maths is visible and testable.
- New, clean virtual environment (`.venv`), separate from the legacy TF `venv/`.

### A2. Data pipeline

| Step | Design |
|---|---|
| DICOM conversion (one-off, Phase 5) | Read with pydicom, apply rescale/VOI LUT, invert `MONOCHROME1`, min-max to 8-bit, resize so the long side is 1024 px keeping aspect ratio, save PNG. Scale every bounding box by the same factor. Record original size, scale factor, sex and age tags in a manifest CSV. Convert in batches so the ~192 GB of DICOM never has to sit on disk at once. |
| Training labels | 3 independent readers per training image. Primary: **majority vote (at least 2 of 3)**, as in the dataset paper. Ablation: soft labels (fraction of readers). Chosen on validation, which uses the same majority rule. |
| Test labels | Official 5-radiologist consensus labels and boxes. Never used for any choice. |
| Lung opacity boxes | Used as-is. Multiple boxes per image are kept as a set. |
| Split | Official 3,000-image test set held out. The 15,000 training images split 85/15 into train/val with multi-label stratification (seeded). No patient IDs exist, so a perceptual-hash near-duplicate check runs across train/val/test and any duplicates are reported and removed from train. |
| Input | Grayscale replicated to 3 channels, ImageNet normalization (matches pretrained weights). Default resolution **512 px** (estimate: fits batch 12 to 16 with AMP on 8 GB). 384 px is the fallback. Letterbox padding keeps aspect ratio instead of stretching. |
| Augmentation (train only) | Rotation ±7°, translation ±5%, scale 0.9 to 1.1, brightness and contrast ±10%. **No horizontal or vertical flip** (heart position matters for Cardiomegaly). No elastic warps, no cutout. |
| Loading | PNGs read from disk per batch, never all in RAM. `num_workers` 4 with `persistent_workers`, Windows-safe `if __name__ == "__main__"` entry points. |

### A3. Models

| Role | Model | Why |
|---|---|---|
| Primary | **ConvNeXt-Tiny** (timm, ImageNet-22k pretrained, fine-tuned on 1k), 28M params | Modern CNN, strong transfer results, clean final feature map for Grad-CAM, fits laptop VRAM at 512 px. |
| Baseline | **ResNet50** (torchvision IMAGENET1K_V2), 25M params | Standard reference; same Grad-CAM layer type. |
| Optional | EfficientNetV2-S, Swin-T | Only if time allows. Swin's token layout makes Grad-CAM less straightforward, so it would be a classification-only comparison. |

Head: global average pool → LayerNorm → Dropout(0.2) → Linear(3). Three independent logits, sigmoid at inference, no softmax.

### A4. Loss

1. Start with `BCEWithLogitsLoss`.
2. Try `pos_weight` (negatives/positives, capped) because effusion (~4%) and opacity (~3.6%) are rare.
3. Try focal loss or ASL **only if** 1 or 2 underperform on validation macro AUPRC. Whatever wins is reported with the losers.

### A5. Training

- Stage 1: backbone frozen, head only, 2 epochs, AdamW LR 1e-3.
- Stage 2: full fine-tune, AdamW, backbone LR 5e-5, head LR 5e-4, weight decay 0.05, 1 epoch linear warmup then cosine decay, up to 25 epochs.
- Early stopping: patience 5 on **validation macro AUPRC** (more informative than AUROC at 3 to 12% prevalence). Validation macro AUROC also logged.
- Mixed precision (fp16 autocast + GradScaler), gradient clipping at 1.0.
- Checkpoints: `last.pt` every epoch (model, optimizer, scheduler, scaler, epoch, RNG states) so training can resume after an interruption; `best.pt` on the selection metric.
- Seeds fixed for Python, NumPy and torch; cudnn benchmark on (documented as a small source of non-determinism).
- Logging: CSV/JSON per epoch (train loss, val loss, per-class AUROC/AUPRC, LR, time, GPU memory); run config saved next to the checkpoint.
- Time estimate: about 12,750 training images per epoch at 512 px. To be measured in the Phase 7 sanity run before any long run.

### A6. Thresholds and calibration

- Per-class thresholds chosen on validation only. Primary rule: maximize F1. Also reported: Youden J and the threshold for 90% sensitivity. Locked before the test set is touched.
- Calibration: reliability diagrams, Brier score and ECE per class, before and after **per-class temperature scaling** fitted on validation.
- The app and report label outputs as "model score (calibrated on validation data)", not as a probability of disease.

### A7. Evaluation (held-out test, run once after all choices are locked)

- Per class: AUROC, AUPRC, precision, recall, specificity, F1, confusion matrix, classification report.
- Macro and micro AUROC, AUPRC and F1.
- 95% CIs by bootstrap (1,000 image-level resamples).
- ROC and PR curves, per-class bar comparisons, ConvNeXt vs ResNet50 with paired bootstrap of the AUROC difference.
- Error analysis: false-positive and false-negative galleries with Grad-CAM, score histograms, co-occurrence analysis (does Cardiomegaly fire on Effusion images?).
- Subgroups: sex and age bands, only where a group has enough positives (target ≥30); otherwise reported as not feasible.
- Shortcut and robustness checks: mask the outer 10% border and text markers and measure the change in AUROC; brightness/contrast perturbation; fraction of CAM energy outside the lung/heart region.

### A8. Explainability

- **Grad-CAM** and **Grad-CAM++** on the final feature map (ConvNeXt `stages[-1]`, ResNet50 `layer4`; 16×16 at 512 px input). One map per class, so co-occurring findings each get their own map.
- Overlays on the original image, side-by-side comparison of the two methods.
- **Localization evaluation** on test images that are positive for a class and have consensus boxes:
  - Pointing game: hit if the CAM peak falls inside any box (with the usual small tolerance).
  - Energy-based pointing game: share of CAM mass inside the boxes.
  - IoU between the box union and the CAM thresholded at its top 20% (plus a threshold sweep).
  - Chance baselines: a centered Gaussian prior and a random map, so results are compared to something.
  - Reported per class, per method, with bootstrap CIs.
- Limitations written up: CAMs are coarse (16×16), boxes overstate pathology extent, effusion boxes are often thin bands, high overlap does not prove correct reasoning, and Grad-CAM does not show causality.

### A9. Gradio app

- Upload PNG/JPG (and DICOM via the same conversion code).
- Shows the image, a table of the 3 scores, each class's threshold, and a positive/negative call.
- Per-class Grad-CAM and Grad-CAM++ overlays side by side, generated for every class (positive ones first).
- Model card tab: dataset, classes, test metrics with CIs, calibration plots, known limitations.
- Disclaimer on every screen: experimental research prototype, not a diagnosis, not a substitute for a radiologist.
- Uses the GPU when available, CPU otherwise. Loads one checkpoint plus its saved thresholds and temperatures.

## Part B. Phase 4 migration plan

### B1. Preserving the old project

The GitHub repo (`main`) only has the October snapshot; most of the November work (docs, Phase 1 to 4 scripts, the updated app and Grad-CAM) exists only on the laptop.

1. Create branch **`legacy-densenet-nih`** from current `main` and commit the full current working tree to it, excluding `venv/`, data, checkpoints and `outputs/` (they stay on disk, already ignored by `.gitignore`). Push it.
2. On `main`, move the old code and docs into **`legacy/`** with `git mv`, so history is kept.
3. Checkpoints (`outputs/weights/*.keras`) and `outputs/evaluation/` stay where they are, untouched. The duplicate submission folders and zips stay on disk but are not committed.
4. Add the verified `full_test_16491` results to `legacy/results/` and a note correcting the per-class table.

### B2. File-by-file plan

| Current file or folder | Action | Notes |
|---|---|---|
| `src/config.py` | Archive | Replaced by `configs/*.yaml`. |
| `src/dataset.py` | Archive | Image-level split leaks patients; TF-specific. |
| `src/model.py` | Archive | Replaced by `src/models/architectures.py`. |
| `src/losses.py` | Archive (ASL idea re-implemented only if needed) | |
| `src/train.py` | Archive | Replaced by `src/training/`. |
| `src/evaluate.py` | Archive | Metric list carried into `src/evaluation/metrics.py`. |
| `src/gradcam.py` | Archive | Wrong target layer; replaced. |
| `src/uncertainty.py`, `src/reliability.py` | Archive | MC-dropout reliability gate replaced by calibration analysis. |
| `app.py` | Archive, then **replace** with `app/app.py` | Layout ideas and disclaimer reused. |
| `scripts/*.py` | Archive | Bootstrap-CI and threshold logic re-implemented in `src/evaluation/`. |
| `notebooks/*.ipynb` | Archive | |
| Root docs (`README.md`, `FINAL_PROJECT_REPORT.md`, etc.) | Archive; new `README.md` written | |
| `requirements.txt` | **Replace** | Short, purpose-built list; legacy freeze kept in `legacy/`. |
| `.gitignore` | **Modify** | Add `.venv/`, `checkpoints/`, `data/raw/`, `data/processed/`, `experiments/*/`, keep images out except `reports/figures/`. |
| `tmp_*.py`, `out_*.txt`, `*.bak`, `src.zip`, `evaluate_out.txt` | Delete (needs your OK) or move to `legacy/scratch/` | Debug leftovers. Default: move, not delete. |
| `submission/`, `ML_CP_Final_Submission/`, `*.zip` | Leave on disk, untracked | Duplicates of the submitted version. |
| `venv/` | Leave on disk | Legacy TF environment. |
| `outputs/` | Leave on disk | Legacy results and checkpoints. |

### B3. New structure (to create)

```
configs/            default.yaml, data_vindr.yaml, model_convnext_t.yaml, model_resnet50.yaml
data/               raw/ (DICOM batches, temporary), processed/ (PNG 1024 + manifest), splits/   [git-ignored]
src/data/           dicom_convert.py, dataset.py, transforms.py, splitting.py, dedup.py
src/models/         architectures.py, losses.py
src/training/       train.py, engine.py, checkpoint.py
src/evaluation/     metrics.py, thresholds.py, calibration.py, evaluate.py, error_analysis.py, subgroups.py, robustness.py
src/explainability/ gradcam.py (Grad-CAM and Grad-CAM++), localization.py, overlay.py
src/utils/          seed.py, logging.py, config.py, paths.py
app/                app.py
scripts/            prepare_vindr.py, make_splits.py, train.py, evaluate.py, explain.py (thin CLIs)
notebooks/          01_dataset_analysis.ipynb
tests/              shape, label-mapping, split-leakage, metric, CAM and checkpoint-resume tests
experiments/        one folder per run: config, logs, curves   [git-ignored except summaries]
checkpoints/        [git-ignored]
reports/            figures/, test_report.md, localization_report.md, model_card.md
legacy/             everything archived above
```

### B4. Order of work after approval

1. Preservation (B1). 2. Skeleton, configs, environment, tests that run on synthetic data. 3. PhysioNet access and download (Phase 5, needs your credentials). 4. Data module + statistics. 5. Models, training, sanity run. 6. Full runs. 7. Evaluation and explainability. 8. App. 9. Final verification.

### B5. Needs your approval

- The preservation steps in B1 (branch, `git mv` into `legacy/`).
- Moving debug leftovers into `legacy/scratch/` (no deletion).
- Starting PhysioNet credentialing for VinDr-CXR (only you can do this: account, CITI course, signing the DUA).
