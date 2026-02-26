# Facial Emotion Recognition using CNNs

A Comparative Study of Custom Architectures and Transfer Learning

## Overview
This project explores facial emotion recognition using Convolutional Neural Networks, comparing two custom-built CNN architectures trained from scratch against a fine-tuned EfficientNetB7 model. The goal was to understand how model size, input resolution, and transfer learning affect classification performance on a 6-class emotion dataset.

**Classes:** anger · disgust · fear · happy · pain · sad

## Part 1 — Custom CNN Architectures

### Architecture Design
Two CNN models were built with identical layer structures but different input resolutions, making input size the primary experimental variable.

Both models follow this structure:  
`Input → Rescaling → Conv2D(128) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(256, Dropout 30%) → Dense(128, Dropout 15%) → Softmax(6)`

- **CNN 1** takes a 300×300×3 input, resulting in ~87 million parameters.
- **CNN 2** takes a 100×100×3 input, resulting in ~8 million parameters — over 10× smaller.

#### CNN 1 Architecture

| Layer | Output Shape | Parameters |
|-------|--------------|------------|
| Rescaling | (None, 300, 300, 3) | 0 |
| Conv2D | (None, 298, 298, 128) | 3,584 |
| MaxPooling2D | (None, 149, 149, 128) | 0 |
| Conv2D | (None, 147, 147, 64) | 73,792 |
| MaxPooling2D | (None, 73, 73, 64) | 0 |
| Flatten | (None, 341056) | 0 |
| Dense | (None, 256) | 87,310,592 |
| Dropout (30%) | (None, 256) | 0 |
| Dense | (None, 128) | 32,896 |
| Dropout (15%) | (None, 128) | 0 |
| Dense (Softmax) | (None, 6) | 774 |
| **Total** | | **87,421,638** |

#### CNN 2 Architecture

| Layer | Output Shape | Parameters |
|-------|--------------|------------|
| Rescaling | (None, 100, 100, 3) | 0 |
| Conv2D | (None, 98, 98, 128) | 3,584 |
| MaxPooling2D | (None, 49, 49, 128) | 0 |
| Conv2D | (None, 47, 47, 64) | 73,792 |
| MaxPooling2D | (None, 23, 23, 64) | 0 |
| Flatten | (None, 33856) | 0 |
| Dense | (None, 256) | 8,667,392 |
| Dropout (30%) | (None, 256) | 0 |
| Dense | (None, 128) | 32,896 |
| Dropout (15%) | (None, 128) | 0 |
| Dense (Softmax) | (None, 6) | 774 |
| **Total** | | **8,778,438** |

### Training Accuracy over Epochs
CNN 1 was trained for 35 epochs, CNN 2 for 30 epochs.

| Epoch | CNN 1 | CNN 2 |
|-------|-------|-------|
| 1 | 0.1952 | 0.2066 |
| 2 | 0.2078 | 0.1998 |
| 3 | 0.2683 | 0.2397 |
| 4 | 0.3425 | 0.2831 |
| 5 | 0.4201 | 0.3539 |
| 6 | 0.6119 | 0.4475 |
| 7 | 0.7922 | 0.5639 |
| 8 | 0.9178 | 0.6884 |
| 9 | 0.9578 | 0.7934 |
| 10 | 0.9783 | 0.8664 |
| 11 | 0.9874 | 0.9258 |
| 12 | 0.9920 | 0.9566 |
| 13 | 0.9897 | 0.9623 |
| 14 | 0.9589 | 0.9874 |
| 15 | 0.9897 | 0.9795 |
| 16 | 0.9292 | 0.9829 |
| 17 | 0.9760 | 0.9852 |
| 18 | **0.9966** | 0.9897 |
| 19 | 0.9600 | 0.9852 |
| 20 | 0.9932 | 0.9874 |
| 21 | 0.9920 | 0.9897 |
| 22 | 0.9852 | 0.9829 |
| 23 | 0.9486 | 0.9863 |
| 24 | 0.9715 | **0.9932** |
| 25 | 0.9932 | 0.9737 |
| 26 | 0.9920 | 0.9909 |
| 27 | 0.9737 | 0.9795 |
| 28 | 0.9943 | 0.9909 |
| 29 | 0.9943 | 0.9863 |
| 30 | 0.9920 | 0.9920 |
| 31 | 0.9475 | — |
| 32 | 0.9943 | — |
| 33 | 0.9954 | — |
| 34 | 0.9954 | — |
| 35 | 0.9646 | — |

*(Bold = peak training accuracy for each model)*

### Test Accuracy

| Model | Test Accuracy |
|-------|---------------|
| CNN 1 (300×300, ~87M params) | 34.9% |
| CNN 2 (100×100, ~8M params) | 39.4% |
| Random baseline (1 in 6) | ~16.7% |

### Observations
Both models plateau in training accuracy relatively early — CNN 1 peaks at epoch 18 and CNN 2 at epoch 24 — after which accuracy oscillates without meaningful improvement. This behavior indicated that both models had converged and additional epochs would not yield gains.

The more interesting finding is that CNN 2, despite being over 10× smaller in parameter count, outperforms CNN 1 on test data. The likely explanation is overfitting: CNN 1's ~87M parameters give it enough capacity to memorize training patterns specific to the higher-resolution images, but these patterns fail to generalize. CNN 2, with only ~8M parameters, is more constrained and ends up learning more generalizable features. This is a good example of the bias-variance tradeoff — a larger model is not always better, especially when the dataset is limited. Both models well exceed random classification performance, confirming that meaningful learning does occur.

## Part 2 — Transfer Learning with EfficientNetB7

### Model Design
EfficientNetB7 was chosen as the pretrained base due to its strong ImageNet performance (~66.7M parameters). All base weights were frozen and a custom classification head was added on top:

```text
EfficientNetB7 (frozen, ~66.7M params)
→ GlobalAveragePooling2D
→ Dense(2048, ReLU)  →  Dropout(30%)
→ Dense(1024, ReLU)  →  Dropout(15%)
→ Dense(6, Softmax)
```
Input size: 300×300×3. Early stopping was applied with `patience=10`, monitoring training loss.

### Training Accuracy over Epochs
Training was capped at 50 epochs but early stopping triggered at epoch 31, after the loss failed to improve for 10 consecutive epochs.

| Epoch | Training Accuracy |
|-------|-------------------|
| 1 | 0.4817 |
| 2 | 0.6986 |
| 3 | 0.8185 |
| 4 | 0.8733 |
| 5 | 0.9053 |
| 6 | 0.9190 |
| 7 | 0.9486 |
| 8 | 0.9498 |
| 9 | 0.9532 |
| 10 | 0.9623 |
| 11 | 0.9612 |
| 12 | 0.9566 |
| 13 | 0.9760 |
| 14 | 0.9806 |
| 15 | 0.9783 |
| 16 | 0.9658 |
| 17 | 0.9806 |
| 18 | 0.9795 |
| 19 | 0.9749 |
| 20 | 0.9749 |
| 21 | 0.9874 |
| 22 | 0.9737 |
| 23 | 0.9840 |
| 24 | 0.9852 |
| 25 | 0.9829 |
| 26 | 0.9795 |
| 27 | 0.9840 |
| 28 | 0.9886 |
| 29 | **0.9909** |
| 30 | 0.9817 |
| 31 | 0.9817 |

*(Bold = peak training accuracy)*

### Test Accuracy Comparison

| Model | Test Accuracy |
|-------|---------------|
| CNN 2 — Best Custom Model | 39.4% |
| EfficientNetB7 (fine-tuned) | 66.5% |

### Observations
The fine-tuned EfficientNetB7 nearly doubles the test accuracy of the best custom model. The core reason is that EfficientNetB7 arrives at this problem with a rich internal representation of visual features — edges, textures, gradients, curves — built from training on millions of ImageNet images. When fine-tuned on the emotion dataset, it doesn't need to learn what an edge or curve looks like from scratch; it already knows, and can immediately focus on learning what combinations of those features correspond to each emotion class.

The custom CNNs, starting from random weights and trained only on the ~1900-image emotion dataset, have a much harder time. There simply isn't enough data to build that kind of feature hierarchy from scratch. Early stopping also proved valuable here — not only did it prevent overfitting by halting at epoch 31 instead of running to 50, it also saved significant compute time.

## Part 3 — Inference on Custom Images
Both models were tested on 10 independently sourced facial emotion images to qualitatively evaluate real-world performance.

### Results

| # | Image | True Label | CNN 2 Prediction | EfficientNet Prediction |
|---|-------|------------|------------------|-------------------------|
| 1 | Happy man | happy | fear | happy ✓ |
| 2 | Sad girl | sad | fear | sad ✓ |
| 3 | Angry man | anger | sad | happy |
| 4 | Scared person | fear | fear ✓ | fear ✓ |
| 5 | Man in pain | pain | sad | pain ✓ |
| 6 | Disgusted person | disgust | sad | anger |
| 7 | Angry person | anger | happy | anger ✓ |
| 8 | Smiling woman | happy | happy ✓ | happy ✓ |
| 9 | Disgusted kid | disgust | disgust ✓ | disgust ✓ |
| 10 | Scared person | fear | fear ✓ | fear ✓ |

| Model | Custom Image Accuracy |
|-------|-----------------------|
| CNN 2 | 40% (4 /  10) |
| EfficientNetB7 | 80% (8 / 10) |

### Analysis

#### Why does CNN 2 struggle?
The custom model's errors follow a clear pattern — it tends to collapse predictions toward a few dominant classes like "fear" or "sad", suggesting it hasn't learned discriminative enough features to separate visually similar emotions. Emotions like disgust, anger, and pain involve overlapping facial muscle movements (furrowed brows, tense jaw, open mouth) and the model likely hasn't seen enough varied examples of each to learn what separates them. The limited training dataset of ~1,900 images spread across 6 classes means roughly 300 examples per emotion — not a lot when trying to capture the full range of how each emotion can present across different people, lighting conditions, and angles.

#### Why does EfficientNetB7 correct most of these errors?
The fine-tuned model gets 8/10 correct, fixing most of CNN 2's mistakes. Its pretrained weights give it a much richer starting point for detecting subtle facial features — the precise shape of an eye, the tension in a mouth, the furrow of a brow — that the custom model has to approximate from scratch. That said, it still misclassifies images 3 and 6 (anger→happy and disgust→anger respectively), which are pairs of emotions that share facial muscle activation patterns and are genuinely difficult to distinguish even for human observers without context. The model also has no access to body language or contextual cues that humans naturally use when reading emotions, which limits performance on ambiguous images.

## Summary

| Model | Test Accuracy | Parameters | Notes |
|-------|---------------|------------|-------|
| CNN 1 (300×300) | 34.9% | ~87M | Likely overfitting |
| CNN 2 (100×100) | 39.4% | ~8M | Better generalization |
| EfficientNetB7 (fine-tuned) | 66.5% | ~66.7M + head | Best overall |
| Random baseline | ~16.7% | — | 1 in 6 chance |

All models substantially outperform random classification. The key takeaway is that transfer learning is extremely effective when labeled data is scarce — fine-tuning a pretrained model on a small dataset consistently outperforms training a custom architecture from scratch, and at far lower computational cost relative to the performance gain.

**Dataset:** 6 Human Emotions for Image Classification (Kaggle) · 
**Framework:** TensorFlow / Keras · 
**Pretrained base:** EfficientNetB7 (ImageNet)
