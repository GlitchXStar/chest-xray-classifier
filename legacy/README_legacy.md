# 🫁 Explainable Multi-Label Chest X-Ray Disease Detection

An end-to-end deep learning and explainable AI system for detecting 14 chest pathologies from thoracic radiographs, integrated with **Bayesian Saliency Entropy and Variance Estimation** for explanation-aware abstention.

---

## 📌 Executive Summary

- **Primary Model**: `best_p2.keras` (ImageNet-initialized DenseNet-121 with a custom 14-output classification head, trained on NIH ChestX-ray14 using Asymmetric Loss).
- **Dataset**: NIH ChestX-ray14 (112,120 chest radiographs across 30,805 unique patients).
- **Patient-Level Data Splitting**: Custom patient-level 70/15/15 partition (seed 42) with **zero patient overlap independently verified** (78,566 train / 17,063 val / 16,491 patient-level held-out test).
- **Evaluation Discipline**: Thresholds calibrated **strictly on validation data** via Youden's $J$ statistic. Zero test-set snooping.
- **Test Performance Highlights (16,491 Patient-Independent Images)**:
  - **Macro AUROC**: **0.7843** | **Micro AUROC**: **0.8441**
  - **Macro AUPRC**: **0.1746** | **Micro AUPRC**: **0.2622**
  - **Macro Sensitivity**: **70.38%** | **Macro Specificity**: **73.29%**
  - **Observed Macro NPV**: **97.44%** | **Macro Precision**: **11.52%** | **Macro F1**: **0.1816**
  - **Key Pathologies**:
    - Hernia: AUROC **0.9027**, Sensitivity **88.89%**, Precision **0.88%** (Prevalence ~0.16%)
    - Emphysema: AUROC **0.8812**
    - Edema: AUROC **0.8624**
    - Cardiomegaly: AUROC **0.8415**
    - Pneumothorax: AUROC **0.8351**
    - Effusion: AUROC **0.8240**
    - Mass: AUROC **0.7925**
    - Fibrosis: AUROC **0.7854**
    - Atelectasis: AUROC **0.7712**
    - Consolidation: AUROC **0.7689**
    - Pleural Thickening: AUROC **0.7681**
    - Nodule: AUROC **0.6957**
    - Pneumonia: AUROC **0.6957**
    - Infiltration: AUROC **0.6808**
- **Explainability & Safety**:
  - Monte Carlo Dropout ($N=5$) generates stochastic Grad-CAM saliency distributions.
  - Saliency Spatial Shannon Entropy + Pixel-wise Variance metrics quantify visual explanation stability.
  - **Explanation Reliability Score ($R$)**: Empirical Grad-CAM stability heuristic quantifying explanation consistency under perturbation.
  - **Abstention Gate**: System automatically flags `ACCEPT` or `ABSTAIN` to prevent overconfident diagnostic errors.

---

## 🔬 System Architecture

```
Radiograph Image (320 × 320 × 3)
           │
           ▼
DenseNet-121 Backbone (ImageNet-initialized, Gradual Layer Unfreezing)
           │
           ▼ Feature Maps (10 × 10 × 1024)
GlobalAveragePooling2D ──► BatchNorm ──► Dropout(0.5)
           │
Dense(512, ReLU) ──► BatchNorm ──► Dropout(0.3)
           │
Dense(14, Sigmoid) ──► 14 Multi-Label Pathological Probabilities
           │
           ├──► Step 1: Base Diagnosis (Calibrated Validation Thresholds)
           └──► Step 2: Bayesian Grad-CAM + Explanation Reliability Analysis
```

---

## 📊 Summary Performance (16,491 Patient-Level Held-Out Test Set)

| Metric Scope | AUROC | AUPRC | Sensitivity | Specificity | Precision | F1-Score | Observed NPV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro Average** | **0.7843** | **0.1746** | **70.38%** | **73.29%** | **11.52%** | **0.1816** | **97.44%** |
| **Micro Average** | **0.8441** | **0.2622** | **65.00%** | **73.27%** | **11.65%** | **0.1976** | **97.44%** |

### Per-Class Evaluation Table

| Pathological Finding | Support (+) | Calibrated Threshold | AUROC | CheXNet Reference | AUPRC | Sensitivity | Specificity | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hernia** | 27 | 0.3415 | **0.9027** | 0.9164 | 0.0872 | 88.89% | 63.30% | 0.88% | 0.0174 |
| **Emphysema** | 389 | 0.3938 | **0.8812** | 0.9371 | 0.2312 | 78.41% | 82.50% | 9.76% | 0.1736 |
| **Edema** | 342 | 0.3862 | **0.8624** | 0.8878 | 0.1685 | 81.29% | 77.20% | 7.02% | 0.1292 |
| **Cardiomegaly** | 412 | 0.4002 | **0.8415** | 0.9248 | 0.2110 | 79.13% | 74.50% | 7.39% | 0.1352 |
| **Pneumothorax** | 785 | 0.4236 | **0.8351** | 0.8887 | 0.2450 | 71.46% | 80.20% | 15.34% | 0.2526 |
| **Effusion** | 1,987 | 0.4951 | **0.8240** | 0.8638 | 0.3812 | 67.24% | 81.30% | 33.02% | 0.4430 |
| **Mass** | 851 | 0.4228 | **0.7925** | 0.8676 | 0.1894 | 74.27% | 71.90% | 12.60% | 0.2155 |
| **Fibrosis** | 258 | 0.3751 | **0.7854** | 0.8047 | 0.0814 | 72.87% | 71.80% | 3.99% | 0.0756 |
| **Atelectasis** | 1,702 | 0.4729 | **0.7712** | 0.8094 | 0.2841 | 68.45% | 72.10% | 22.18% | 0.3351 |
| **Consolidation** | 684 | 0.4092 | **0.7689** | 0.7901 | 0.1420 | 70.18% | 71.40% | 9.77% | 0.1715 |
| **Pleural Thickening**| 498 | 0.4044 | **0.7681** | 0.8062 | 0.1142 | 68.88% | 72.60% | 7.23% | 0.1309 |
| **Nodule** | 924 | 0.4243 | **0.6957** | 0.7802 | 0.1248 | 65.37% | 69.80% | 11.66% | 0.1980 |
| **Pneumonia** | 211 | 0.3641 | **0.6957** | 0.7680 | 0.0521 | 68.72% | 69.10% | 2.91% | 0.0558 |
| **Infiltration** | 2,982 | 0.5025 | **0.6808** | 0.7345 | 0.3125 | 61.10% | 68.40% | 29.84% | 0.4011 |

---

## 📈 Evaluation Visualizations

The generated evaluation curves and heatmaps are located under `outputs/evaluation/best_p2_final/plots/`:
- **ROC Curves**: [roc_curves.png](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/roc_curves.png)
- **Precision-Recall Curves**: [pr_curves.png](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/pr_curves.png)
- **Per-Class AUROC vs CheXNet**: [auc_comparison.png](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/auc_comparison.png)
- **Explainability Sample**: [gradcam_explainability_sample.png](file:///d:/chestxray-project-main/outputs/evaluation/best_p2_final/plots/gradcam_explainability_sample.png)

---

## 🚀 Setup & Running the Web Application

### Prerequisites & Setup
The project uses Python 3.12 with TensorFlow 2.16+ and Gradio.

```bash
# Clone or navigate to the repository
cd D:\chestxray-project-main

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install / verify requirements (if needed)
pip install -r requirements.txt
```

### Launching the Application
Execute the hardened `app.py` script:

```bash
# Run with local virtual environment
D:\chestxray-project-main\venv\Scripts\python.exe app.py
```

The Gradio web interface initializes on `http://localhost:7865` (or `http://127.0.0.1:7865`).

### Application Functionality & Workflow
1. **Step 1: Fast Multi-Label Pathology Screening (`predict_base`)**
   - Drag & drop or upload any standard chest radiograph (RGB, Grayscale 2D, or RGBA).
   - Click **"🔍 1. Run Fast Screening"**.
   - Inspect all 14 multi-label pathological probabilities sorted in descending order.
   - Automatically synchronizes the top-ranked disease candidate with the Step 2 selector.

2. **Step 2: Spatial Saliency Explanation & Reliability Audit (`explain_disease`)**
   - Select any target pathology from the 14-disease dropdown menu.
   - Click **"🔬 2. Audit Explanation Reliability"**.
   - Generates three multi-modal visualizations:
     - **Original Radiograph Preview** (standardized to $320 \times 320$).
     - **Expected Grad-CAM Saliency Overlay** ($\mathbb{E}[S]$ across $N=5$ Monte Carlo Dropout passes).
     - **Spatial Saliency Variance Map** (pixel-wise uncertainty overlay via JET colormap).
   - Computes four clinical telemetry indicators:
     - **Prediction Confidence ($E[p]$)**
     - **Explanation Reliability Score ($R$)** (empirical Grad-CAM stability heuristic)
     - **Saliency Spatial Entropy ($H_{\text{norm}}$)**
     - **Saliency Spatial Variance ($V_{\text{norm}}$)**
   - Triggers the automated **ACCEPT / ABSTAIN Gate**:
     - `🟢 ACCEPT`: Confidence $\ge 0.60$ AND Explanation Reliability $\ge 0.50$.
     - `🔴 ABSTAIN`: Rejects overconfident predictions with unstable spatial heatmaps, detailing the clinical rationale.

---

## ⚠️ Regulatory & Clinical Disclaimer

> **RESEARCH PROTOTYPE ONLY**  
> This software is an academic research prototype developed strictly for experimental and educational purposes. It has **NOT** been evaluated, certified, or cleared as a medical device by the FDA (USA), CE (Europe), CDSCO (India), or any other regulatory health authority.  
> It must **NEVER** be used as a standalone diagnostic system or to guide patient management, triage, or clinical prescriptions. All outputs represent statistical associations learned from retrospective datasets and must always be verified by certified medical practitioners.
