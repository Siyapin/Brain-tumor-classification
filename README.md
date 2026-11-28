# Brain Tumor Classification Using Fine-Tuned Xception Architecture

An automated, lightweight deep learning framework for multi-class brain tumor identification from MRI scans (**Glioma, Meningioma, Pituitary, and No Tumor**). Built using a fine-tuned **Xception (Extreme Inception)** backbone, this model achieves high diagnostic precision within a compact **88 MB** footprint, making it viable for resource-constrained clinical settings (aligned with **UN SDG 3: Good Health and Well-being**).

---

## Key Highlights
* **Lightweight & Efficient:** Compact **88 MB** model size—nearly half the size of ResNet101 (171 MB)—while outperforming heavier architectures.
* **Data-Scale Resilient:** Evaluated across both a large-scale dataset (7,200 MRI scans) and a small-scale scarcity dataset (394 MRI scans) to validate generalization.
* **Architectural Decoupling:** Uses depthwise separable convolutions to separate spatial filtering from cross-channel correlations, preventing "feature blurring" along irregular tumor margins.

---

## Model Architecture
* **Input Standardization:** `299 × 299 × 3` RGB MRI scans
* **Base Backbone:** Pre-trained **Xception** (frozen ImageNet weights for transfer learning)
* **Dimensionality Reduction:** Global Average Pooling (GAP) layer to minimize parameters and prevent overfitting
* **Classification Head:** Dense layer (`1024 units`, `ReLU` activation) + `30% Dropout` regularization
* **Output Layer:** `4-unit Softmax` layer (*Glioma, Meningioma, Pituitary, No Tumor*)

---

## Benchmark Results

### Dataset I: Large-Scale Evaluation (7,200 MRI Scans)

| Model | Testing Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| EfficientNetB0 | 58.11% | 0.8214 | 0.0657 | 0.1200 |
| ConvNeXT | 63.98% | 0.9028 | 0.5478 | 0.6800 |
| ResNet101 (171 MB) | 70.55% | 0.7443 | 0.6529 | 0.7000 |
| Inception | 53.81% | 0.7350 | 0.2261 | 0.3500 |
| **Fine-Tuned Xception (Proposed - 88 MB)** | **90.18%** | **0.9086** | **0.8975** | **0.9030** |

### Dataset II: Small-Scale / Data-Scarcity Evaluation (394 MRI Scans)

| Model | Testing Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: |
| EfficientNetB0 | 34.26% | 0.1817 | 0.0233 |
| ConvNeXT | 47.44% | 0.6500 | 0.0124 |
| ResNet101 | 46.15% | 0.7857 | 0.1410 |
| Inception | 29.49% | 0.2017 | 0.1245 |
| **Fine-Tuned Xception (Proposed)** | **71.79%** | **0.7105** | **0.6923** |

---

## Getting Started

### Prerequisites
* Python 3.8+
* TensorFlow / Keras

### Installation
```bash
git clone https://github.com
cd brain-tumor-classification-xception
pip install -r requirements.txt
```

### Usage
1. Download the brain tumor MRI dataset from Kaggle and place it in a local `data/` directory.
2. Open `notebooks/` in Jupyter Notebook or Google Colab.
3. Run the preprocessing and fine-tuning cells to train or evaluate the model.

---

## Author
**Barath VK - Faiz**  
Department of Engineering, SRM Institute of Science & Technology
