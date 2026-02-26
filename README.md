# Human Emotion Image Classification with CNNs

A deep learning project exploring facial emotion recognition across 6 categories, comparing custom-built CNN architectures against a fine-tuned pretrained model (EfficientNetB7).

**Classes:** `anger` · `disgust` · `fear` · `happy` · `pain` · `sad`

---

## Project Structure

```
emotion-classification-cnn/
│
├── emotion_classification.py   # Main training & evaluation script
├── report.pdf                  # Full results & analysis writeup
│
├── models/
│   ├── cnn1_300x300.keras      # Custom CNN 1 (300×300 input, ~87M params)
│   └── cnn2_100x100.keras      # Custom CNN 2 (100×100 input, ~8M params)
│
├── test_images/                # 10 real-world images used for error analysis
│   └── ...
│
└── README.md
```

---

## Overview

This project investigates how well CNNs can classify human facial emotions, comparing:
- Two custom CNN architectures built from scratch
- A fine-tuned EfficientNetB7 model using transfer learning

---

## Models

### Custom CNNs (Trained from Scratch)

Both models share the same layer structure but differ in input resolution:

`Input → Rescaling → Conv2D → MaxPooling2D → Conv2D → MaxPooling2D → Flatten → Dense (Dropout 30%) → Dense (Dropout 15%) → Softmax Output`

| Model | Input Size | Parameters | Test Accuracy |
|-------|-----------|------------|---------------|
| CNN 1 | 300×300×3 | ~87M | 34.9% |
| CNN 2 | 100×100×3 | ~8M  | **39.4%** |

CNN 2 outperformed CNN 1 despite being 10× smaller — likely due to reduced overfitting on the limited dataset.

---

### Transfer Learning — EfficientNetB7

Fine-tuned EfficientNetB7 (~66.7M parameters) with all base weights frozen and a custom classification head:

```
EfficientNetB7 (frozen) → GlobalAveragePooling2D
→ Dense(2048, ReLU, Dropout 30%)
→ Dense(1024, ReLU, Dropout 15%)
→ Dense(6, Softmax)
```

Early stopping (patience=10) was used. Training halted at epoch 31.

| Model | Test Accuracy |
|-------|---------------|
| Best Custom CNN (CNN 2) | 39.4% |
| Fine-tuned EfficientNetB7 | **66.5%** |

Transfer learning nearly **doubled** the accuracy of the best custom CNN.

---

## Error Analysis

Both models were tested on 10 independently sourced facial emotion images:

| Model | Correct / 10 |
|-------|-------------|
| Custom CNN (CNN 2) | 4/10 |
| Fine-tuned EfficientNetB7 | 8/10 |

The fine-tuned model successfully corrected most errors made by the custom CNN, benefiting from rich low-level feature representations (edges, textures, curves) learned during ImageNet pretraining.

---

## Results Summary

| Model | Test Accuracy | Notes |
|-------|--------------|-------|
| CNN 1 (300×300) | 34.9% | 35 epochs |
| CNN 2 (100×100) | 39.4% | 30 epochs |
| EfficientNetB7 fine-tuned | **66.5%** | Early stopped at epoch 31 |
| Random baseline | ~16.7% | 1 in 6 chance |

All models significantly outperform random classification.

---

## Dataset

[6 Human Emotions for Image Classification](https://www.kaggle.com/) — available on Kaggle.  
6 balanced emotion categories: anger, disgust, fear, happy, pain, sad.

---

## Setup & Usage

```bash
pip install tensorflow keras numpy matplotlib
python emotion_classification.py
```

The script will train both CNNs, fine-tune EfficientNetB7, run inference on the test images, and save models to the `models/` directory.

---

## Tech Stack

- Python 3.x
- TensorFlow / Keras
- EfficientNetB7 (pretrained on ImageNet)
- NumPy · Matplotlib
