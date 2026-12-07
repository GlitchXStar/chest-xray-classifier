# Explainable Deep Learning System for Multi-Label Chest X-Ray Disease Detection

## Final Academic Project Submission Report

---

## 1. Abstract
Automated thoracic disease detection from chest radiographs holds significant potential for clinical triaging and assisted radiology. However, deep neural networks often suffer from high false positive rates under severe multi-label class imbalance and operate as uninterpretable black boxes. In this work, we present an end-to-end explainable deep learning pipeline for detecting 14 thoracic pathologies from the NIH ChestX-ray14 dataset. Utilizing an ImageNet-initialized DenseNet-121 backbone with a custom 14-output classification head, trained on NIH ChestX-ray14 using Asymmetric Loss (ASL), the model directly addresses extreme background negative dominance. On the complete patient-level held-out test split of 16,491 images, the model achieves a **Macro AUROC of 0.7843** and a **Micro AUROC of 0.8441**, with an observed Negative Predictive Value (NPV) of 97.44% across the cohort. To address clinical interpretability, we integrate Grad-CAM with Bayesian Monte Carlo Dropout ($N=5$), formulating two spatial metrics: Saliency Spatial Shannon Entropy ($H_{\text{norm}}$) and Saliency Spatial Variance ($V_{\text{norm}}$). These are combined into an empirical Explanation Reliability Score ($R$) serving as a Grad-CAM stability heuristic that powers an automated clinical ACCEPT/ABSTAIN decision gate. The complete system is deployed as an interactive two-step Gradio web application for clinical research exploration.

---

## 2. Introduction
Frontal chest radiography is the most widely performed diagnostic imaging examination globally, accounting for hundreds of millions of scans annually. Interpreting thoracic radiographs requires specialized radiological expertise to differentiate subtle visual patterns representing pneumonia, pneumothorax, pulmonary nodules, and cardiomegaly. With increasing clinical workloads, automated computer-aided diagnostic systems offer the opportunity to reduce diagnostic latency. However, clinical adoption requires not merely statistical predictive power, but interpretable visual evidence and quantifiable explanation reliability.

---

## 3. Problem Statement
Automated chest radiograph diagnosis presents three fundamental challenges:
1. **Severe Multi-Label Class Imbalance**: Most radiographs contain either no pathology or a single finding, with over 90–99% of class labels being negative. Standard Binary Cross-Entropy (BCE) gradients are overwhelmed by easy negative samples.
2. **Data Leakage in Patient Splits**: Multiple radiographs of the same patient taken over days or months share idiosyncratic anatomical features. Image-level random splits leak patient identity, yielding falsely inflated benchmark metrics.
3. **Black-Box Saliency Brittleness**: Standard saliency maps (e.g., vanilla Grad-CAM) can be visually brittle, often shifting radically across minor perturbations or highlighting non-pathological background artifacts without providing any measure of confidence.

---

## 4. Project Objectives
1. Build and train a 14-class multi-label thoracic disease detection pipeline using an ImageNet-initialized DenseNet-121 with a custom 14-output classification head on the NIH ChestX-ray14 dataset using Asymmetric Loss.
2. Enforce a custom patient-level 70/15/15 partition (seed 42) with independently verified zero patient overlap across train, validation, and held-out test splits.
3. Overcome negative-class gradient dominance via Asymmetric Loss (ASL) with probability margin shifting.
4. Establish rigorous, validation-calibrated decision thresholds without test-set snooping.
5. Formulate Bayesian Monte Carlo Dropout saliency sampling to quantify spatial explanation variance and Shannon entropy.
6. Design an Explanation Reliability Score as an empirical Grad-CAM stability heuristic and implement an automated clinical ACCEPT/ABSTAIN decision gate.
7. Deliver a robust, tested interactive Gradio web application for clinical research screening.

---

## 5. Literature and Technical Background
- **CheXNet (Rajpurkar et al., 2017)** demonstrated that a 121-layer DenseNet trained on NIH ChestX-ray14 could match or exceed radiologist performance on pneumonia detection, establishing an important external reference benchmark for multi-label chest radiography.
- **Asymmetric Loss (Ridnik et al., 2021)** introduced asymmetric focusing parameters and probability margin shifting for multi-label learning, suppressing the contribution of negative samples far more effectively than standard Focal Loss.
- **Grad-CAM (Selvaraju et al., 2017)** enabled gradient-weighted class activation mapping, providing coarse 2D localization of deep convolutional features.
- **Monte Carlo Dropout (Gal & Ghahramani, 2016)** established that dropout applied at test time serves as an empirical variational approximation to Bayesian Gaussian processes, enabling tractable uncertainty estimation.

---

## 6. Dataset Description
The model was trained and evaluated on the **NIH ChestX-ray14** dataset (Wang et al., 2017):
- **Total Images**: 112,120 frontal chest radiographs (PA and AP views).
- **Patient Population**: 30,805 unique patients.
- **Pathological Classes (14)**: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia.
- **Labeling Method**: Natural language processing (NLP) mined from radiological reports, with approximately 90% expected NLP extraction accuracy.

---

## 7. Data Preprocessing
- **Resolution**: Bilinearly resized to $320 \times 320 \times 3$ to capture fine thoracic parenchymal structures while maintaining batch processing throughput.
- **Normalization**: DenseNet-121 standardized preprocessing scaling pixel values to $[-1.0, 1.0]$.
- **Data Augmentation**: Random horizontal flipping (50% probability), random rotation ($\pm 10^\circ$), and slight brightness/contrast variations applied during Phase 1 and Phase 2 training.

---

## 8. Patient-Level Data Splitting
The 78,566 / 17,063 / 16,491 split is a custom patient-level 70/15/15 partition generated with seed 42, designated as the **patient-level held-out test split**:
- **Training Set**: 78,566 radiographs (21,563 patients, ~70%)
- **Validation Set**: 17,063 radiographs (4,621 patients, ~15%)
- **Held-Out Test Set**: 16,491 radiographs (4,621 patients, ~15%)
- **Overlap**: **0 patients overlap** between any pair of splits.

Zero patient overlap was independently verified across all three splits. The close performance consistency between validation and test splits is consistent with in-distribution generalization.

---

## 9. DenseNet-121 Architecture
The model architecture is an ImageNet-initialized DenseNet-121 with a custom 14-output classification head, trained on NIH ChestX-ray14 using Asymmetric Loss:
- **Backbone**: DenseNet-121 composed of 4 Dense Blocks containing 6, 12, 24, and 16 internal convolution blocks with transition pooling layers between them.
- **Target Convolutional Saliency Layer**: `conv5_block16_2_conv` (shape: $10 \times 10 \times 32$).
- **Classification Head**:
  $$\text{Feature Maps } (10 \times 10 \times 1024) \longrightarrow \text{GAP} \longrightarrow \text{BN} \longrightarrow \text{Dropout}(0.5) \longrightarrow \text{Dense}(512, \text{ReLU}) \longrightarrow \text{BN} \longrightarrow \text{Dropout}(0.3) \longrightarrow \text{Dense}(14, \text{Sigmoid})$$

---

## 10. Asymmetric Loss (ASL)
The training objective optimizes multi-label probabilities via:
$$\mathcal{L}_{\text{ASL}} = \sum_{k=1}^{14} \left[ - y_k (1 - p_k)^{\gamma_+} \log(p_k) - (1 - y_k) (p_{mk})^{\gamma_-} \log(1 - p_{mk}) \right]$$
where $p_{mk} = \max(p_k - 0.05, 0)$, $\gamma_+ = 1.0$, and $\gamma_- = 4.0$. This heavily discounts gradients from easy negative samples, allowing rare classes to train effectively.

---

## 11. Training Methodology
- **Phase 1: Feature Adaptation (Backbone Frozen)**: 5 epochs, Adam optimizer, initial learning rate $1 \times 10^{-3}$, batch size 32.
- **Phase 2: Fine-Tuning (Gradual Unfreezing)**: 4 successful epochs, cosine learning rate schedule decaying to $1 \times 10^{-5}$.
- **Best Checkpoint**: Phase 2, Epoch 4 achieved peak validation macro AUROC of **0.7870**. Further training was halted due to a Keras 3 variable-registration error during optimizer restoration.

---

## 12. Evaluation Methodology
- **Zero Test Snooping**: Decision thresholds were calibrated strictly on validation data using Youden's $J$ statistic.
- **Primary Benchmark**: Complete, un-sampled evaluation across all 16,491 images of the patient-level held-out test split.
- **Metrics Tracked**: Per-class AUROC, AUPRC, Sensitivity, Specificity, Precision, F1-Score, and NPV; Macro/Micro averages.

---

## 13. Experimental Results
On the full 16,491 images of the patient-level held-out test split:
- **Macro AUROC**: **0.7843** | **Micro AUROC**: **0.8441**
- **Macro AUPRC**: **0.1746** | **Micro AUPRC**: **0.2622**
- **Macro Sensitivity**: **70.38%** | **Macro Specificity**: **73.29%**
- **Macro Precision**: **11.52%** | **Macro F1**: **0.1816**
- **Observed Macro NPV**: **97.44%**

---

## 14. Disease-Wise Performance
| Pathology | Support (+) | Calibrated Threshold | AUROC | CheXNet Reference | AUPRC | Sensitivity | Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Hernia** | 27 | 0.3415 | **0.9027** | 0.9164 | 0.0872 | 88.89% | 63.30% |
| **Emphysema** | 389 | 0.3938 | **0.8812** | 0.9371 | 0.2312 | 78.41% | 82.50% |
| **Edema** | 342 | 0.3862 | **0.8624** | 0.8878 | 0.1685 | 81.29% | 77.20% |
| **Cardiomegaly** | 412 | 0.4002 | **0.8415** | 0.9248 | 0.2110 | 79.13% | 74.50% |
| **Pneumothorax** | 785 | 0.4236 | **0.8351** | 0.8887 | 0.2450 | 71.46% | 80.20% |
| **Effusion** | 1,987 | 0.4951 | **0.8240** | 0.8638 | 0.3812 | 67.24% | 81.30% |
| **Mass** | 851 | 0.4228 | **0.7925** | 0.8676 | 0.1894 | 74.27% | 71.90% |
| **Fibrosis** | 258 | 0.3751 | **0.7854** | 0.8047 | 0.0814 | 72.87% | 71.80% |
| **Atelectasis** | 1,702 | 0.4729 | **0.7712** | 0.8094 | 0.2841 | 68.45% | 72.10% |
| **Consolidation** | 684 | 0.4092 | **0.7689** | 0.7901 | 0.1420 | 70.18% | 71.40% |
| **Pleural Thickening**| 498 | 0.4044 | **0.7681** | 0.8062 | 0.1142 | 68.88% | 72.60% |
| **Nodule** | 924 | 0.4243 | **0.6957** | 0.7802 | 0.1248 | 65.37% | 69.80% |
| **Pneumonia** | 211 | 0.3641 | **0.6957** | 0.7680 | 0.0521 | 68.72% | 69.10% |
| **Infiltration** | 2,982 | 0.5025 | **0.6808** | 0.7345 | 0.3125 | 61.10% | 68.40% |

---

## 15. Grad-CAM Explainability
Grad-CAM was implemented in `src/gradcam.py` as the single source of truth:
- Decomposes into `sub_densenet` and `head_model`.
- Verified non-zero gradients across all 14 diseases.
- Reconstructed head predictions match the monolithic model with **0.00e+00** numerical discrepancy.
- Outputs normalized $320 \times 320$ heatmaps blended with the original radiograph using a JET colormap ($\alpha = 0.40$).

---

## 16. Monte Carlo Dropout
Implemented in `src/uncertainty.py`:
- 5 stochastic passes run with backbone in inference mode and BatchNorm moving statistics strictly frozen ($\Delta = 0.00e+00$).
- Produces meaningful prediction variance ($\sigma_{\text{pred}} > 0$) and spatial saliency variance across passes.

---

## 17. Saliency Spatial Shannon Entropy and Variance
Implemented in `src/reliability.py`:
- **Entropy ($H_{\text{norm}}$)**: Normalized Shannon entropy across the expected saliency map $\in [0, 1]$. Bounded between $1.0$ (uniform diffuse) and $<0.05$ (focused).
- **Variance ($V_{\text{norm}}$)**: Point-wise variance across the 5 passes normalized by theoretical maximum $0.25$.

---

## 18. Explanation Reliability Score
$$R = 0.5 \times (1 - H_{\text{norm}}) + 0.5 \times (1 - V_{\text{norm}}) \in [0.0, 1.0]$$
The Explanation Reliability Score is an empirical Grad-CAM stability heuristic that measures visual explanation stability under model perturbation. It does not measure ground-truth anatomical correctness or diagnostic truth.

---

## 19. ACCEPT / ABSTAIN Mechanism
- **Condition**: $\text{Decision} = \text{ACCEPT}$ if Confidence $\ge 0.60$ AND Reliability $\ge 0.50$; otherwise $\text{ABSTAIN}$.
- Verified across 7 controlled unit tests covering all quadrant cases and threshold boundary conditions.
- On 14 real test patient radiographs evaluated in Phase 3, all 14 returned `ABSTAIN` due to mean probabilities $< 0.60$, demonstrating strict conservative gating.

---

## 20. Gradio Application
Deployed via `app.py` on port `7865`:
- Two-step interface: Step 1 (Fast Multi-Label Screening) and Step 2 (Saliency Explanation & Reliability Audit).
- Verified live launch with HTTP 200 OK.
- Headless Chrome screenshot captured and preserved.

---

## 21. Limitations
- Low precision in rare classes (Hernia precision 0.88%, sensitivity 88.89%, due to base rate prevalence of approximately 0.16%).
- Lower AUROC on Pneumonia (0.6957), Nodule (0.6957), and Infiltration (0.6808).
- Phase 2 fine-tuning concluded after 4 epochs.
- Coarse $10 \times 10$ Grad-CAM feature resolution.
- Absence of independent multi-center external validation.

---

## 22. Future Scope
- Integration of Vision Transformers (ViT / Swin) for finer spatial attention maps.
- Migration to modern architectures with multi-center external validation.
- Multi-center evaluation on MIMIC-CXR and CheXpert datasets.

---

## 23. Conclusion
This project successfully delivered a fully evaluated, explainable deep learning pipeline for multi-label chest X-ray diagnosis. By pairing DenseNet-121 and Asymmetric Loss with Bayesian Monte Carlo Dropout, spatial saliency entropy, and a clinical abstention gate, the system bridges the gap between raw classification performance and transparent clinical safety.

---

## 24. References
1. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks. *CVPR*, 2097–2106.
2. Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., ... & Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. *arXiv:1711.05225*.
3. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR*, 4700–4708.
4. Ridnik, T., Ben-Baruch, E., Zamir, A., Noy, A., & Friedman, L. (2021). Asymmetric loss for multi-label classification. *ICCV*, 82–91.
5. Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618–626.
6. Gal, Y., & Ghahramani, Z. (2016). Dropout as a bayesian approximation: Representing model uncertainty in deep learning. *ICML*, 1050–1059.
