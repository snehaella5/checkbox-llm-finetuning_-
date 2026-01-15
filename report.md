# Checkbox State Classification using Multi-Modal Models

## Overall Approach
The goal of this project was to improve checkbox state identification (checked, unchecked, ambiguous) using a multi-modal vision-language model. Instead of training a vision model from scratch, I leveraged CLIP (ViT-B/32), which aligns visual and textual representations effectively.

Two datasets were used:
1. FUNSD document images (real-world noisy data)
2. A synthetically generated checkbox dataset to improve visual consistency and class separability

The approach combined vision-only fine-tuning and vision-text contrastive learning.

---

## Dataset Preparation
### Dataset Sources
- **FUNSD** (Hugging Face): Document images containing form elements
- **Synthetic Dataset**: Programmatically generated checkbox images with controlled labels

### Observations
- FUNSD does not contain explicit checkbox labels, so labels were weakly assigned.
- Synthetic data helped reduce ambiguity and improved convergence.
- Class imbalance and visual similarity between unchecked and ambiguous checkboxes were major challenges.

---

## Data Preprocessing
- Images converted to RGB and resized to 224×224
- Labels mapped to integer classes
- Synthetic images created using PIL for consistency
- CLIPProcessor used for standardized preprocessing

This ensured compatibility with CLIP’s vision transformer.

---

## Training Setup
- **Model:** CLIP ViT-B/32
- **Framework:** PyTorch + Hugging Face
- **Optimizer:** AdamW
- **Learning Rate:** 5e-5
- **Epochs:** 5
- **Hardware:** NVIDIA Tesla T4 GPU

Training was performed on GPU to ensure faster experimentation.

---

## Results and Accuracy Improvements
### Baseline (Vision-only Classifier)
- Accuracy: ~35%
- Model overfit ambiguous class

### Improved (Vision + Text Contrastive Training)
- Accuracy: ~45%
- Better alignment between checkbox visuals and textual labels

Synthetic data significantly stabilized training but ambiguity between classes remained challenging.

---

## Error Analysis
- Ambiguous checkboxes were often confused with unchecked
- Small dataset size limited generalization
- CLIP’s zero-shot bias influenced predictions

---

## Challenges and Learnings
- Dataset quality matters more than model size
- Synthetic data can meaningfully improve low-resource settings
- Multi-modal alignment is effective but requires careful prompt design

Future improvements include data augmentation, better labeling, and larger synthetic datasets.

---

## Conclusion
This project demonstrates a practical fine-tuning workflow for multi-modal models under limited data conditions. Despite modest accuracy, the pipeline is reproducible and extensible for production use.
