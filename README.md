# Pneumonia Detection using CNN (PyTorch)

## Overview
This project builds a convolutional neural network (CNN) to classify chest X-ray images into two classes:
- NORMAL
- PNEUMONIA

## Features
- Custom CNN model
- Data augmentation
- Binary classification
- ROC Curve & Confusion Matrix
- Model checkpoint saving

## Dataset
Chest X-ray dataset organized as:
train / val / test folders with class subfolders

## Run
```bash
pip install -r requirements.txt
python main.py

# Pneumonia Detection from Chest X-rays

Binary classification of chest X-rays (Normal vs Pneumonia) using PyTorch.
Built as a production-structured CV project demonstrating class imbalance
handling, optimal threshold selection, GradCAM explainability, and REST API serving.

---

## Results

| Experiment | Model     | Balanced | Threshold | Val_acc | Test_acc | Recall | F1   | AUC  |
|------------|-----------|----------|-----------|---------|----------|--------|------|------|
| exp_01     | SimpleCNN | No       | 0.97      | 0.95    | 0.84     | 0.96   | 0.88 | 0.92 |
| exp_02     | SimpleCNN | Yes      | 0.93      | 0.90    | 0.87     | 0.92   | 0.90 | 0.94 |                   
| exp_03     | ResNet18  | No       | 0.53      | 0.94    | 0.90     | 0.97   | 0.92 | 0.95 |                   
| exp_04     | ResNet18  | Yes      | 0.49      | 0.94    | 0.90     | 0.98   | 0.92 | 0.95 |                   



*Threshold selected via Youden's J criterion on the ROC curve.

---

## Key Design Decisions

**Class imbalance (Pneumonia:Normal ≈ 3:1)**
- `WeightedRandomSampler` balances mini-batches during training
- `pos_weight` in `BCEWithLogitsLoss` is computed *dynamically* from
  the actual train split — no hardcoded constants

**Validation set**
- Original Kaggle val set has only ~16 images — too small for reliable metrics
- We split training 80/20 (stratified) to produce a proper validation set

**Threshold selection**
- Never fixed at 0.5 or 0.7; we sweep the full ROC curve
- Default strategy: Youden's J (maximises sensitivity + specificity)
- Configurable to F1 or recall-priority (min_recall) for clinical use cases


## Project Structure

```
xray-pneumonia-detector/
├── src/
│   ├── config_loader.py   # dot-accessible YAML config singleton
│   ├── dataset.py         # DataLoader factory + weighted sampler
│   ├── model.py           # SimpleCNN & ResNet18
│   ├── train.py           # training loop + LR scheduler
│   ├── evaluate.py        # ROC threshold sweep + confusion matrix
│   └── gradcam.py         # GradCAM heatmap visualisation
├── configs/
│   └── config.yaml        # ALL hyperparameters — edit here, not in code
├── notebooks/
│   └── EDA.ipynb          # exploratory data analysis
├── outputs/
│   ├── models/            # saved checkpoints
│   └── plots/             # loss curves, ROC, confusion matrix, GradCAM
├── requirements.txt

```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (requires Kaggle API key)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data
unzip data/chest-xray-pneumonia.zip -d data

# 3. Configure experiment
#    Edit configs/config.yaml — change architecture, epochs, scheduler, etc.

# 4. Train
python -m src.train

# 5. Evaluate with threshold sweep + GradCAM
python -m src.evaluate

# 6. Start inference API
uvicorn api.main:app --reload --port 8000
```

---

## API Usage

```bash
# Health check
curl http://localhost:8000/health

# Predict
curl -X POST http://localhost:8000/predict \
     -F "file=@path/to/xray.jpg"

# Response
{
  "label": "PNEUMONIA",
  "probability": 0.8743,
  "threshold_used": 0.46,
  "confidence": 0.7486,
  "model_architecture": "ResNet18"
}
```

---

## GradCAM Examples

| Normal X-ray | Pneumonia X-ray |
|:---:|:---:|
| ![normal](outputs/plots/gradcam_normal.png) | ![pneumonia](outputs/plots/gradcam_pneumonia.png) |

*Red regions = high activation. Model correctly attends to lung parenchyma.*

---

## Requirements

```
torch>=2.0
torchvision>=0.15
grad-cam>=1.4
fastapi>=0.100
uvicorn>=0.23
Pillow>=9.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
pyyaml>=6.0
pandas>=2.0
numpy>=1.24
```

---

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
— Kermany et al., Cell 2018.
5,863 JPEG images, binary labels: NORMAL / PNEUMONIA.