# Legacy project (archived)

Explainable multi-label chest X-ray classification, first version:
TensorFlow/Keras, DenseNet-121, NIH ChestX-ray14 (14 classes), Asymmetric Loss, Grad-CAM, Gradio.

- Exact original layout: branch `legacy-densenet-nih`.
- Here the code was moved unchanged into `legacy/`. `app.py` still expects the checkpoint at
  `outputs/weights/best_p2.keras` relative to its own folder, so to run it, check out the
  `legacy-densenet-nih` branch and use the old `venv/`.
- Checkpoints and evaluation outputs stay in the top-level `outputs/` folder (git-ignored).
- Verified test metrics: `results/full_test_16491/` (see its NOTE.md).
- Audit of this version: `../docs/rebuild/01_phase1_audit_summary.md`.
