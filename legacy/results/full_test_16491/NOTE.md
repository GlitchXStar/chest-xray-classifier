# Verified legacy test results

Source: Colab output folder `full_test_16491`, supplied by the project owner on 2026-12-07.
Every metric was recomputed from `predictions.csv` (16,491 images, 4,621 patients) and matches
`summary_metrics.json` and `per_class_metrics.csv` exactly.

The per-class table in `legacy/docs/EXPERIMENT_RESULTS.md` does NOT match these results
(different per-class AUROCs, supports and thresholds). Use the files in this folder instead.
The Colab Grad-CAM check in that run reported 0 of 6 heatmaps verified.
