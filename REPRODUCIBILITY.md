# Reproducibility Guide & Execution Protocol

## Complete Verification & Deployment Instructions

---

## 1. Computational Environment & System Specifications

- **Operating System**: Windows 11 / Linux (Ubuntu 22.04 LTS / Colab Debian)
- **Python Version**: **Python 3.12** (Windows native venv: `D:\chestxray-project-main\venv\Scripts\python.exe`)
- **Key Dependencies**:
  - `tensorflow == 2.16.1` (Keras 3 backend)
  - `gradio == 4.28.3` (Interactive web UI)
  - `numpy == 1.26.4`
  - `opencv-python == 4.9.0.80`
  - `matplotlib == 3.8.4`
  - `scikit-learn == 1.4.2`
  - `pandas == 2.2.2`

---

## 2. Checkpoint Verification (Authenticity Guarantee)

The final operational weights are stored in:
`outputs/weights/best_p2.keras`

Verify model integrity via SHA-256 before running:
```powershell
# PowerShell verification
Get-FileHash -Algorithm SHA256 "outputs/weights/best_p2.keras"
```
**Expected SHA-256 Digest**:
`24da681c5fde2fe1233fc642e6989e8f1f721be7689aca4915f5e52995bef27d`

---

## 3. Dataset Setup & Patient Split Protocol

1. Download the NIH ChestX-ray14 dataset (112,120 frontal thoracic radiographs).
2. Ensure images are resized or placed in `D:\NIH Chest Xray Dataset\images-224\images-224` (or Colab storage).
3. The dataset split is a **custom patient-level 70/15/15 partition generated with seed 42**, designated as the **patient-level held-out test split**:
   - Group by `Patient ID` (unique patient identifier prefix in filename).
   - Partition into 70% Train (78,566 images), 15% Validation (17,063 images), 15% Held-Out Test (16,491 images).
   - Zero patient overlap was independently verified across all three subsets.

---

## 4. Running the Interactive Gradio Application

To launch the clinical screening web application locally:

```powershell
# From project root directory
& "D:\chestxray-project-main\venv\Scripts\python.exe" app.py
```

The server initializes on port `7865`:
- **Local URL**: `http://localhost:7865/` or `http://127.0.0.1:7865/`
- **Features**:
  - Upload radiograph (RGB, Grayscale, RGBA).
  - Fast multi-label inference across all 14 conditions.
  - Bayesian Grad-CAM saliency explanation overlay.
  - Spatial uncertainty variance map.
  - Explanation Reliability Score & ACCEPT / ABSTAIN gate banner.

---

## 5. Standalone Quality & Regression Verification Commands

Run the test suites developed across Phases 2, 3, and 4:

```powershell
# Phase 2: Grad-CAM Decomposition & Gradient Flow (All 14 Classes)
& "D:\chestxray-project-main\venv\Scripts\python.exe" scripts/test_gradcam_phase2.py

# Phase 2: Architecture & Numerical Identity Audit (0.00e+00 difference)
& "D:\chestxray-project-main\venv\Scripts\python.exe" scripts/verify_phase2_architecture_consistency.py

# Phase 3: Reliability Mathematics, BN Freezing & Real Image Validation
& "D:\chestxray-project-main\venv\Scripts\python.exe" scripts/finish_phase3.py

# Phase 4: Gradio Callback & Live HTTP Server Probe
& "D:\chestxray-project-main\venv\Scripts\python.exe" scripts/test_app_phase4.py
```

---

## 6. Full Test Evaluation in Google Colab

The complete 16,491-image patient-level held-out test evaluation notebook is located at:
[`notebooks/02_current_colab_pipeline.ipynb`](file:///d:/chestxray-project-main/notebooks/02_current_colab_pipeline.ipynb)

Execution workflow:
1. Open in Google Colab with GPU runtime enabled (T4 or V100).
2. Mount Google Drive containing dataset and `best_p2.keras`.
3. Execute Section *"FINAL FULL NIH TEST SET EVALUATION"*.
4. Outputs are saved to Google Drive under `ML_CP/outputs/full_test_16491/`.
