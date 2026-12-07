# Model Methodology & Algorithmic Formulation

## Technical Architecture, Optimization & Uncertainty Modeling

---

## 1. Deep Neural Network Architecture

The model architecture is an **ImageNet-initialized DenseNet-121 with a custom 14-output classification head, trained on NIH ChestX-ray14 using Asymmetric Loss**. DenseNet-121 connects each layer to every other layer in a feed-forward fashion, preserving feature reuse and mitigating vanishing gradients.

```
Input Radiograph: (320 × 320 × 3)
      │
      ▼
DenseNet-121 Convolutional Backbone (ImageNet Pretrained)
(4 Dense Blocks, 3 Transition Layers)
      │
      ▼ Target Saliency Layer: 'conv5_block16_2_conv' (10 × 10 × 32)
      ▼ Final Feature Maps: (10 × 10 × 1024)
GlobalAveragePooling2D ('gap')
      │
BatchNormalization ('head_bn', frozen running stats)
      │
Dropout(0.5, name='drop1')  ◄── Stochastic in MC Dropout
      │
Dense(512, activation='relu', name='fc1')
      │
BatchNormalization ('fc_bn', frozen running stats)
      │
Dropout(0.3, name='drop2')  ◄── Stochastic in MC Dropout
      │
Dense(14, activation='sigmoid', name='predictions')
      │
      ▼
14 Multi-Label Probability Outputs: \hat{y} \in [0, 1]^{14}
```

---

## 2. Asymmetric Loss (ASL) Formulation

Standard Binary Cross-Entropy (BCE) struggles with multi-label chest radiograph datasets where over 95% of labels are negative. We adopted **Asymmetric Loss (ASL)** (Ridnik et al., 2021) to decouple positive and negative gradient contributions and shift the probability distribution via an asymmetric margin $m$:

$$\mathcal{L}_{\text{ASL}} = \sum_{k=1}^K \left[ - y_k (1 - p_k)^{\gamma_+} \log(p_k) - (1 - y_k) (p_{mk})^{\gamma_-} \log(1 - p_{mk}) \right]$$

where:
- $y_k \in \{0, 1\}$ is the ground-truth binary label for pathology $k$.
- $p_k = \sigma(z_k)$ is the sigmoid probability output.
- $p_{mk} = \max(p_k - m, 0)$ is the shifted probability applying margin $m \ge 0$.
- $\gamma_+$ is the positive focusing parameter (configured to $\gamma_+ = 1.0$).
- $\gamma_-$ is the negative focusing parameter (configured to $\gamma_- = 4.0$).
- $m$ is the probability margin (configured to $m = 0.05$).

By setting $\gamma_- > \gamma_+$, gradients from easy negative background regions are strongly suppressed, preventing trivial zero-prediction local minima.

---

## 3. Grad-CAM Model Decomposition & Saliency Formulation

To produce localized visual explanations without architectural distortion, `src/gradcam.py` decomposes the trained wrapper model into two sub-models:
1. `sub_densenet`: Maps `input_image` $\rightarrow$ `[conv5_block16_2_conv.output, densenet121.output]`
2. `head_model`: Maps `densenet121.output` $\rightarrow$ `predictions` using cloned trained weights.

### Mathematical Formulation
For target pathology $c$:
1. Compute the gradient of the class activation $y^c$ with respect to feature map activations $A^k$ of the final conv layer:
   $$\frac{\partial y^c}{\partial A^k}$$
2. Compute neuron importance weights $\alpha_k^c$ via Global Average Pooling:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i, j}^k}$$
3. Compute the Class Activation Map as a linear combination followed by a Rectified Linear Unit (ReLU):
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
4. Min-max normalize to $[0, 1]$ and bilinearly upsample to $(320 \times 320)$.

---

## 4. Bayesian Monte Carlo Dropout Uncertainty Modeling

Rather than treating a single deterministic forward pass as infallible, we implement Monte Carlo Dropout (Gal & Ghahramani, 2016) as a variational approximation to a Gaussian Process:

- **Inference Mode Invariant**: The DenseNet-121 backbone executes deterministically (`training=False`).
- **Batch Normalization Invariant**: Both `head_bn` and `fc_bn` remain strictly frozen (`training=False`) so that population running statistics $\mu$ and $\sigma^2$ are never updated.
- **Stochastic Sampling**: Classification head dropout layers execute stochastically (`training=True`):
  - `drop1` (rate 0.5)
  - `drop2` (rate 0.3)
- Exactly $N=5$ forward and backward passes generate:
  - $N$ stochastic scalar predictions: $\{p_1^c, \dots, p_N^c\}$
  - $N$ stochastic Grad-CAM saliency maps: $\{S_1^c, \dots, S_N^c\}$

---

## 5. Explanation Reliability Metrics & Gate Logic

### A. Expected Saliency Map
$$\mathbb{E}[S] = \frac{1}{N} \sum_{i=1}^N S_i^c, \quad \text{normalized such that } \max(\mathbb{E}[S]) = 1.0$$

### B. Saliency Spatial Shannon Entropy
Interprets the normalized pixel activations of $\mathbb{E}[S]$ as a 2D spatial probability distribution:
$$q_j = \frac{\mathbb{E}[S]_j}{\sum_{k=1}^M \mathbb{E}[S]_k + \epsilon}, \quad H = - \sum_{j=1}^M q_j \ln(q_j)$$
Normalized by maximum spatial entropy $\ln(M)$ where $M = 320 \times 320 = 102,400$:
$$H_{\text{norm}} = \frac{H}{\ln(102,400)} \in [0.0, 1.0]$$
- $H_{\text{norm}} \approx 1.0$: Diffuse, scattered, uninformative activation.
- $H_{\text{norm}} < 0.10$: Concentrated, localized anatomical focus.

### C. Spatial Saliency Variance
Measures the point-wise stability of saliency maps across dropout perturbations:
$$\sigma_j^2 = \frac{1}{N} \sum_{i=1}^N (S_{i, j}^c - \mathbb{E}[S]_j)^2, \quad \bar{V} = \frac{1}{M} \sum_{j=1}^M \sigma_j^2$$
Normalized by the theoretical maximum variance of $0.25$ for values bounded in $[0, 1]$:
$$V_{\text{norm}} = \frac{\bar{V}}{0.25} \in [0.0, 1.0]$$

### D. Explanation Reliability Score ($R$)
$$R = W_{\text{entropy}} \times (1 - H_{\text{norm}}) + W_{\text{variance}} \times (1 - V_{\text{norm}})$$
Configured with equal weights $W_{\text{entropy}} = 0.5$ and $W_{\text{variance}} = 0.5$.

The **Explanation Reliability Score ($R$)** is an **empirical Grad-CAM stability heuristic** quantifying the geometric consistency and spatial compactness of saliency maps under stochastic dropout perturbations. It serves as an internal stability metric and does not certify ground-truth anatomical or radiological correctness.

### E. Clinical Abstention Gate Logic
$$\text{Decision} = \begin{cases} 
\text{ACCEPT}, & \text{if } \mathbb{E}[p] \ge \tau_{\text{conf}} \text{ AND } R \ge \tau_{\text{rel}} \\ 
\text{ABSTAIN}, & \text{otherwise} 
\end{cases}$$
Configured thresholds:
- $\tau_{\text{conf}} = 0.60$ (Confidence threshold)
- $\tau_{\text{rel}} = 0.50$ (Explanation reliability threshold)
