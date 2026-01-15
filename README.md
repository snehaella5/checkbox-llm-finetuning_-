# Checkbox Identification using Multi-Modal Fine-Tuning

## Overview
This project fine-tunes a multi-modal vision-language model to classify checkbox states:
- Checked
- Unchecked
- Ambiguous

The model is trained using CLIP with both real-world document data and synthetic checkbox images.

---

## Repository Structure
checkbox-llm-finetuning/
├── notebook/
├── data/
├── inference/
├── fastapi_app/
├── report.md
├── README.md


---

## Model
- **Base Model:** openai/clip-vit-base-patch32
- **Framework:** PyTorch
- **GPU:** Tesla T4

---

## Training
Training is performed in `checkbox_finetuning.ipynb`.  
GPU usage is verified before training.

---

## Evaluation
Metrics:
- Accuracy
- Precision / Recall / F1-score

Results improved from ~35% to ~45% after synthetic data augmentation.

---

## Inference
Run inference using:
```bash
python inference/infer.py