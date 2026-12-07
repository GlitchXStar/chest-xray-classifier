# Visual Artifacts & Figures Index

## Comprehensive Index of Genuine Evaluation Visualizations

This index catalogs all verified visualization assets generated throughout the project. No synthetic or stock graphics are used; all assets are derived directly from the trained model checkpoint (`best_p2.keras`) and genuine radiographs from the NIH ChestX-ray14 dataset.

---

## 1. Primary Evaluation Plots (outputs/evaluation/best_p2_final/plots/)

| Figure Name | Description | Absolute Link |
|:---|:---|:---|
| **ROC Curves** | Complete multi-label Receiver Operating Characteristic curves across all 14 disease classes with Micro and Macro averages. | [`roc_curves.png`](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/roc_curves.png) |
| **Precision-Recall Curves** | Precision-Recall trajectories for all 14 conditions, illustrating precision trade-offs under class imbalance. | [`pr_curves.png`](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/pr_curves.png) |
| **AUROC Comparison vs CheXNet** | Comparative bar chart benchmarking our ImageNet-initialized model against the published Stanford CheXNet results across all conditions. | [`auc_comparison.png`](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/auc_comparison.png) |
| **Grad-CAM Explanations Sample** | Multi-panel diagnostic localization panel comparing original radiographs with colorized Grad-CAM heatmaps. | [`gradcam_explainability_sample.png`](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/gradcam_explainability_sample.png) |

---

## 2. Phase 2: Grad-CAM Verification Assets (outputs/evaluation/gradcam_phase2/)

| Figure Name | Description | Absolute Link |
|:---|:---|:---|
| **Original Radiograph** | Real NIH test radiograph (`00000001_000.png`) used for Phase 2 gradient verification. | [`original_xray.png`](file:///d:/chestxray-project-main/outputs/evaluation/gradcam_phase2/original_xray.png) |
| **Grad-CAM Heatmap** | High-resolution JET heatmap for target pathology *Cardiomegaly* generated from `conv5_block16_2_conv`. | [`gradcam_heatmap.png`](file:///d:/chestxray-project-main/outputs/evaluation/gradcam_phase2/gradcam_heatmap.png) |
| **Grad-CAM Overlay** | Alpha-blended radiograph with Grad-CAM heatmap ($\alpha = 0.40$). | [`gradcam_overlay.png`](file:///d:/chestxray-project-main/outputs/evaluation/gradcam_phase2/gradcam_overlay.png) |
| **Uncertainty Variance Map** | Spatial variance map demonstrating feature stability across stochastic passes. | [`uncertainty_variance_map.png`](file:///d:/chestxray-project-main/outputs/evaluation/gradcam_phase2/uncertainty_variance_map.png) |
| **Phase 2 Comparison Panel** | 4-panel comprehensive figure (Original, Expected Saliency, Overlay, Variance Map). | [`gradcam_comparison_panel.png`](file:///d:/chestxray-project-main/outputs/evaluation/gradcam_phase2/gradcam_comparison_panel.png) |

---

## 3. Phase 3: Reliability & Uncertainty Assets (outputs/evaluation/reliability_phase3/)

| Figure Name | Description | Absolute Link |
|:---|:---|:---|
| **Phase 3 Multi-Modal Example** | 6-panel clinical figure showing Original, Expected Saliency, Overlay, Variance Map, 3-Pass Saliency Strip, and Telemetry Summary. | [`reliability_example.png`](file:///d:/chestxray-project-main/outputs/evaluation/reliability_phase3/reliability_example.png) |
| **Reliability Metrics CSV** | Full metrics table across 14 distinct real NIH patient radiographs. | [`reliability_metrics.csv`](file:///d:/chestxray-project-main/outputs/evaluation/reliability_phase3/reliability_metrics.csv) |
| **Unit Test Audit JSON** | Controlled 7-case unit-test verification of the ACCEPT/ABSTAIN decision gate. | [`accept_abstain_summary.json`](file:///d:/chestxray-project-main/outputs/evaluation/reliability_phase3/accept_abstain_summary.json) |

---

## 4. Phase 4: Gradio Web Application Assets (outputs/evaluation/app_phase4/)

| Figure Name | Description | Absolute Link |
|:---|:---|:---|
| **Gradio Live UI Screenshot** | Full-viewport (1280x1024) browser screenshot of the running clinical application captured via headless Chrome. | [`gradio_app_screenshot.png`](file:///d:/chestxray-project-main/outputs/evaluation/app_phase4/gradio_app_screenshot.png) |
| **Prediction Results JSON** | Output of `predict_base()` across multiple image formats. | [`prediction_test_results.json`](file:///d:/chestxray-project-main/outputs/evaluation/app_phase4/prediction_test_results.json) |
| **Explainability Results JSON** | Output of `explain_disease()` across 3 target diseases. | [`explainability_test_results.json`](file:///d:/chestxray-project-main/outputs/evaluation/app_phase4/explainability_test_results.json) |
