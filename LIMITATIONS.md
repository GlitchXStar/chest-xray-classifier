# Project Limitations & Clinical Risk Analysis

## Candid Academic Self-Audit

---

## 1. Class Imbalance & Low Precision/F1 in Rare Conditions

Although the model achieves strong discrimination (Macro AUROC of **0.7843** and Micro AUROC of **0.8441** on the 16,491-image patient-level held-out test split), its Positive Predictive Value (Precision) is low across rare conditions:
- **Macro Precision**: **11.52%** | **Macro F1**: **0.1816**
- For extremely rare conditions like *Hernia* (prevalence approximately 0.16%), precision is **0.88%** with a sensitivity of **88.89%** and an AUROC of **0.9027**.
- **Clinical Implication**: The model demonstrates a high observed Negative Predictive Value (**NPV = 97.44%**), indicating that negative predictions are reliably associated with the absence of labeled pathology in this test cohort. However, it cannot be utilized as a definitive confirmatory diagnostic tool due to false positive burdens in low-prevalence classes.

---

## 2. Challenging Pathologies (Pneumonia, Nodule, Infiltration)

Performance remains relatively weak on specific diffuse or small-nodular conditions:
- **Pneumonia**: AUROC of **0.6957** (compared to CheXNet benchmark of 0.7680). The radiological presentation of pneumonia frequently overlaps with atelectasis, consolidation, and pulmonary edema, complicating automated extraction without clinical history.
- **Nodule**: AUROC of **0.6957** (CheXNet 0.7802). Small solitary pulmonary nodules often occupy only a few dozen pixels on a 320x320 radiograph, suffering significant signal loss during downsampling through 4 pooling stages.
- **Infiltration**: AUROC of **0.6808** (CheXNet 0.7345). Infiltration is inherently ill-defined in radiology reports and exhibits high label noise in NLP-mined labels.

---

## 3. Incomplete Phase 2 Fine-Tuning

- Due to an unexpected Keras 3 variable-registration exception encountered during optimizer state restoration at Epoch 5, fine-tuning was halted after **4 successful Phase 2 epochs**.
- While Phase 2 reached its peak validation macro AUROC of **0.7870** at Epoch 4, the originally planned 15 epochs of fine-tuning could not be completed. Additional epochs with warm-restarted learning rates might yield incremental gains.

---

## 4. Nature of Explanation Reliability Scoring

- The **Explanation Reliability Score ($R$)** is an **empirical Grad-CAM stability heuristic** that quantifies the geometric and spatial stability of Grad-CAM gradient maps across stochastic Monte Carlo Dropout forward passes.
- **Critical Distinction**: Stability does *NOT* equal diagnostic correctness. A model could consistently focus on a spurious artifact (such as a chest drain tube, surgical clip, or text marker) with zero spatial variance and low entropy, achieving a high reliability score while highlighting the wrong anatomical feature.
- Human radiological verification remains non-negotiable.

---

## 5. Grad-CAM Spatial Limitations

- Grad-CAM heatmaps are computed at the final convolutional layer (`conv5_block16_2_conv`), where spatial feature resolution is reduced to $10 \times 10$ pixels.
- Bilinearly upsampling from $10 \times 10$ to $320 \times 320$ creates smooth, diffuse highlight regions rather than precise pathology contour boundaries. It cannot delineate exact margins for radiation therapy or surgical resection.

---

## 6. Lack of Independent External Hospital Cohort Validation

- The evaluation was conducted strictly on the patient-level held-out test split of NIH ChestX-ray14 (custom 70/15/15 partition, seed 42).
- While zero patient overlap was independently verified between train, validation, and test sets, the model has not been evaluated on external datasets (such as CheXpert from Stanford, MIMIC-CXR from Beth Israel Deaconess, or PadChest from Spain).
- Domain shift arising from different X-ray machine manufacturers, radiographic exposure parameters, and demographic variations has not been quantified.

---

## 7. Regulatory & Clinical Boundary

> [!IMPORTANT]
> This system is an academic research prototype. It has **NOT** been approved, cleared, or certified as a medical device by the FDA (USA), CE (Europe), CDSCO (India), or any other medical regulatory agency. It is not intended for primary diagnosis, patient triage, clinical prescription, or automated clinical workflows.
