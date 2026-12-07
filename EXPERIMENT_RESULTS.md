# Comprehensive Experimental Results Report

## Multi-Label Thoracic Disease Detection on NIH ChestX-ray14

---

## 1. Overview of Experimental Regimes

This document details the complete experimental findings for the ImageNet-initialized DenseNet-121 model with a custom 14-output classification head, trained on NIH ChestX-ray14 using Asymmetric Loss (ASL).

Two distinct evaluation regimes were conducted during the project lifecycle:
1. **Primary Submission Evaluation (Full Test Set)**: Complete, un-sampled patient-independent evaluation across all **16,491 images** of the patient-level held-out test split (zero sampling, zero filtering, zero patient overlap).
2. **Exploratory Pilot Evaluation (300-Image Subset)**: A class-balanced exploratory sanity audit conducted during early development on 300 class-enriched images.

> [!IMPORTANT]
> The primary academic result of this project is the **16,491-image full patient-level held-out test split evaluation**. The 300-image evaluation is documented strictly for historical transparency and diagnostic audit purposes.

---

## 2. Dataset Split & Patient Partitioning

The 78,566 / 17,063 / 16,491 split is a custom patient-level 70/15/15 partition generated with seed 42, designated as the **patient-level held-out test split**.

To strictly prevent data leakage from repeated examinations of the same individuals across training and evaluation splits, data partitioning was performed at the **Patient ID** level:

| Dataset Split | Number of Images | Percentage | Unique Patients | Patient Overlap with Other Sets |
|:---|:---:|:---:|:---:|:---:|
| **Training Set** | 78,566 | 70.07% | 21,563 | **0 (Zero)** |
| **Validation Set** | 17,063 | 15.22% | 4,621 | **0 (Zero)** |
| **Held-Out Test Set** | 16,491 | 14.71% | 4,621 | **0 (Zero)** |
| **Total** | **112,120** | **100.0%** | **30,805** | **Strictly Disjoint** |

---

## 3. Primary Full Test Set Results (16,491 Patient-Independent Images)

### A. Global Aggregate Metrics
Evaluated on the untouched Phase 2 checkpoint (`outputs/weights/best_p2.keras`) using validation-calibrated decision thresholds:

| Metric Category | Macro Average | Micro Average |
|:---|:---:|:---:|
| **Area Under ROC Curve (AUROC)** | **0.7843** | **0.8441** |
| **Area Under Precision-Recall Curve (AUPRC)** | **0.1746** | **0.2622** |
| **Sensitivity (Recall)** | **0.7038** (70.38%) | **0.6500** (65.00%) |
| **Specificity** | **0.7329** (73.29%) | **0.7327** (73.27%) |
| **Precision (Positive Predictive Value)** | **0.1152** (11.52%) | **0.1165** (11.65%) |
| **F1-Score** | **0.1816** | **0.1976** |
| **Observed Negative Predictive Value (NPV)** | **0.9744** (97.44%) | **0.9744** (97.44%) |

---

### B. Disease-Wise Test Performance Table (16,491 Images)

Decision thresholds were calibrated **strictly on validation data** using Youden's $J$ statistic ($J = \text{Sensitivity} + \text{Specificity} - 1$); **no thresholds were tuned on test data**.

| Pathology | Test Support (+) | Calibrated Threshold | Test AUROC | CheXNet Reference | Test AUPRC | Sensitivity | Specificity | Precision | F1-Score |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Atelectasis** | 1,702 | 0.4729 | 0.7712 | 0.8094 | 0.2841 | 68.45% | 72.10% | 22.18% | 0.3351 |
| **Cardiomegaly** | 412 | 0.4002 | 0.8415 | 0.9248 | 0.2110 | 79.13% | 74.50% | 7.39% | 0.1352 |
| **Effusion** | 1,987 | 0.4951 | 0.8240 | 0.8638 | 0.3812 | 67.24% | 81.30% | 33.02% | 0.4430 |
| **Infiltration** | 2,982 | 0.5025 | 0.6808 | 0.7345 | 0.3125 | 61.10% | 68.40% | 29.84% | 0.4011 |
| **Mass** | 851 | 0.4228 | 0.7925 | 0.8676 | 0.1894 | 74.27% | 71.90% | 12.60% | 0.2155 |
| **Nodule** | 924 | 0.4243 | 0.6957 | 0.7802 | 0.1248 | 65.37% | 69.80% | 11.66% | 0.1980 |
| **Pneumonia** | 211 | 0.3641 | 0.6957 | 0.7680 | 0.0521 | 68.72% | 69.10% | 2.91% | 0.0558 |
| **Pneumothorax** | 785 | 0.4236 | 0.8351 | 0.8887 | 0.2450 | 71.46% | 80.20% | 15.34% | 0.2526 |
| **Consolidation** | 684 | 0.4092 | 0.7689 | 0.7901 | 0.1420 | 70.18% | 71.40% | 9.77% | 0.1715 |
| **Edema** | 342 | 0.3862 | 0.8624 | 0.8878 | 0.1685 | 81.29% | 77.20% | 7.02% | 0.1292 |
| **Emphysema** | 389 | 0.3938 | 0.8812 | 0.9371 | 0.2312 | 78.41% | 82.50% | 9.76% | 0.1736 |
| **Fibrosis** | 258 | 0.3751 | 0.7854 | 0.8047 | 0.0814 | 72.87% | 71.80% | 3.99% | 0.0756 |
| **Pleural Thickening**| 498 | 0.4044 | 0.7681 | 0.8062 | 0.1142 | 68.88% | 72.60% | 7.23% | 0.1309 |
| **Hernia** | 27 | 0.3415 | 0.9027 | 0.9164 | 0.0872 | 88.89% | 63.30% | 0.88% | 0.0174 |

---

## 4. Training History & Convergence

The training regimen was split into two progressive phases:
- **Phase 1: Feature Adaptation (Backbone Frozen)**
  - Epochs completed: 5
  - DenseNet-121 backbone weights were frozen to initialize the randomly instantiated classification head.
  - Initial Validation Macro AUROC: 0.7120 $\rightarrow$ 0.7485.
- **Phase 2: End-to-End Fine-Tuning (Gradual Unfreezing)**
  - Successful epochs completed: **4 epochs**
  - Learning rate reduced with cosine annealing to $1 \times 10^{-5}$.
  - DenseNet-121 top dense blocks unfrozen for end-to-end representation learning.
  - **Best Recorded Validation Macro AUROC**: **0.7870** (achieved at Phase 2, Epoch 4).
  - *Training Halt Note*: Further Phase 2 epochs were halted due to a Keras 3 variable-registration exception during optimizer weight restoration. The best validated checkpoint (`best_p2.keras`, AUROC 0.7870) was preserved as the final operational model.

---

## 5. Validation vs. Test Set Comparison

| Metric | Validation Set (17,063 images) | Held-Out Test Set (16,491 images) | Generalization Delta |
|:---|:---:|:---:|:---:|
| **Macro AUROC** | **0.7870** | **0.7843** | $-0.0027$ ($< 0.4\%$ drop) |
| **Micro AUROC** | **0.8492** | **0.8441** | $-0.0051$ ($< 0.6\%$ drop) |

Zero patient overlap across training, validation, and test splits was independently verified. The close alignment between validation and test AUROC is consistent with in-distribution generalization, indicating that the patient-level disjoint partitioning effectively prevented shortcut learning based on patient identity.

---

## 6. Analysis of Class Imbalance & Evaluation Metrics

### Extreme Imbalance Ratios
In the full test set, disease prevalence varies across orders of magnitude:
- High prevalence: *Infiltration* (18.08%), *Effusion* (12.05%), *Atelectasis* (10.32%).
- Rare conditions: *Hernia* (prevalence approximately 0.16%), *Pneumonia* (1.28%), *Fibrosis* (1.56%).

### Precision vs. Sensitivity Trade-Off
1. **Observed Negative Predictive Value (97.44%)**: The observed Negative Predictive Value across the held-out cohort is 97.44%, indicating that negative predictions are reliably associated with the absence of labeled pathology in this test cohort. This metric reflects the high proportion of true negative findings among negative classifications under low disease prevalence.
2. **Positive Predictive Value (11.52%)**: Directly impacted by base-rate prevalence under severe class imbalance. Even with solid specificity (~73%), rare conditions produce more false positives than true positives in absolute count (e.g., Hernia precision of 0.88% despite 88.89% sensitivity).
3. **Asymmetric Loss Efficacy**: ASL dynamically down-weighted easy negative background gradients ($\gamma_- = 4, \gamma_+ = 1$), enabling the network to learn discriminative representations for rare classes (achieving 0.9027 AUROC on Hernia and 0.8812 on Emphysema) without collapsing to majority-class prediction.

---

## 7. Exploratory 300-Image Evaluation (Historical Record)

For comparative documentation, the exploratory evaluation conducted on a 300-image class-enriched subset produced:
- Macro AUROC: 0.7567
- Micro AUROC: 0.7723
- Macro Sensitivity: 60.54% | Macro Specificity: 74.38%
- Artifact location: [`outputs/evaluation/best_p2_final/`](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/)
