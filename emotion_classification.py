"""
Facial Emotion Recognition using Convolutional Neural Networks
==============================================================
Compares two custom CNN architectures trained from scratch against
a fine-tuned EfficientNetB7 model for 6-class emotion classification.

Classes: anger, disgust, fear, happy, pain, sad
Dataset: 6 Human Emotions for Image Classification (Kaggle)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import Model
from keras.models import load_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import EfficientNetB7
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.layers import Input, Rescaling, Conv2D, Dense, Flatten, MaxPooling2D, Dropout


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

DATASET_DIR = "6 Emotions for image classification"
MODELS_DIR = "models"
TEST_IMAGES_DIR = "test_images"
SEED = 0
VAL_SPLIT = 0.2
CLASS_NAMES = ["anger", "disgust", "fear", "happy", "pain", "sad"]

os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

def load_dataset(image_size):
    train = image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VAL_SPLIT,
        subset="training",
        label_mode="categorical",
        seed=SEED,
        image_size=image_size
    )
    test = image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VAL_SPLIT,
        subset="validation",
        label_mode="categorical",
        seed=SEED,
        image_size=image_size
    )
    return train, test


# ─────────────────────────────────────────────
# Model Definitions
# ─────────────────────────────────────────────

def build_cnn(input_shape):
    """
    Builds a lightweight CNN for image classification.
    Architecture: Input -> Rescaling -> Conv2D -> MaxPool -> Conv2D -> MaxPool
                  -> Flatten -> Dense (Dropout) -> Dense (Dropout) -> Softmax
    """
    model = Sequential([
        Input(input_shape),
        Rescaling(1 / 255),
        Conv2D(128, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.15),
        Dense(6, activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_efficientnet_model():
    """
    Builds a transfer learning model using EfficientNetB7 as a frozen feature extractor
    with a custom classification head for 6-class emotion recognition.
    """
    base_model = EfficientNetB7(include_top=False)
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(2048, activation="relu")(x)
    x = Dropout(0.3)(x)
    x = Dense(1024, activation="relu")(x)
    x = Dropout(0.15)(x)
    output = Dense(6, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(loss="categorical_crossentropy", metrics=["accuracy"])
    return model


# ─────────────────────────────────────────────
# Training Utilities
# ─────────────────────────────────────────────

def print_training_accuracy(history, model_name):
    epochs = range(1, len(history.history["accuracy"]) + 1)
    df = pd.DataFrame({
        "Epoch": epochs,
        f"Training Accuracy ({model_name})": history.history["accuracy"]
    })
    print(f"\nTraining Accuracy — {model_name}")
    print(df.to_string(index=False))


def evaluate_model(model, test_set, model_name):
    score = model.evaluate(test_set, verbose=0)
    print(f"Test Accuracy [{model_name}]: {round(score[1], 3)}")
    return round(score[1], 3)


# ─────────────────────────────────────────────
# Inference Utilities
# ─────────────────────────────────────────────

def load_image_for_model(filepath, size):
    img = load_img(filepath, target_size=size)
    arr = img_to_array(img)
    return arr.reshape(1, size[0], size[1], 3)


def predict_emotion(model, img_array, class_names=CLASS_NAMES):
    probs = model.predict(img_array, verbose=0).round(3)
    predicted_class = class_names[probs.argmax()]
    return probs, predicted_class


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # ── CNN 1: 300×300 input ──────────────────
    print("\n" + "="*50)
    print("CNN 1 — 300×300 input (~87M parameters)")
    print("="*50)

    train_300, test_300 = load_dataset((300, 300))
    cnn1 = build_cnn((300, 300, 3))
    cnn1.summary()

    history_cnn1 = cnn1.fit(train_300, epochs=35, verbose=2)
    print_training_accuracy(history_cnn1, "CNN 1")
    acc_cnn1 = evaluate_model(cnn1, test_300, "CNN 1")
    cnn1.save(os.path.join(MODELS_DIR, "cnn1_300x300.keras"))


    # ── CNN 2: 100×100 input ──────────────────
    print("\n" + "="*50)
    print("CNN 2 — 100×100 input (~8M parameters)")
    print("="*50)

    train_100, test_100 = load_dataset((100, 100))
    cnn2 = build_cnn((100, 100, 3))
    cnn2.summary()

    history_cnn2 = cnn2.fit(train_100, epochs=30, verbose=2)
    print_training_accuracy(history_cnn2, "CNN 2")
    acc_cnn2 = evaluate_model(cnn2, test_100, "CNN 2")
    cnn2.save(os.path.join(MODELS_DIR, "cnn2_100x100.keras"))


    # ── Custom CNN Comparison ─────────────────
    print("\nCustom CNN Results:")
    print(pd.DataFrame({
        "Model": ["CNN 1 (300×300)", "CNN 2 (100×100)"],
        "Test Accuracy": [acc_cnn1, acc_cnn2]
    }).to_string(index=False))


    # ── EfficientNetB7 Fine-Tuning ────────────
    print("\n" + "="*50)
    print("Transfer Learning — EfficientNetB7 (fine-tuned)")
    print("="*50)

    efficientnet_model = build_efficientnet_model()
    early_stop = EarlyStopping(monitor="loss", patience=10)

    history_eff = efficientnet_model.fit(
        train_300,
        epochs=50,
        verbose=2,
        callbacks=[early_stop]
    )
    print_training_accuracy(history_eff, "EfficientNetB7 Fine-tuned")
    acc_eff = evaluate_model(efficientnet_model, test_300, "EfficientNetB7")


    # ── Transfer Learning Comparison ──────────
    print("\nTransfer Learning vs Best Custom CNN:")
    print(pd.DataFrame({
        "Model": ["CNN 2 — Best Custom (100×100)", "EfficientNetB7 Fine-tuned"],
        "Test Accuracy": [acc_cnn2, acc_eff]
    }).to_string(index=False))


    # ── Inference on Custom Images ────────────
    print("\n" + "="*50)
    print("Inference on Custom Test Images")
    print("="*50)

    test_image_files = [
        ("Happy-Guy.jpg",                   "happy"),
        ("sad_gir.jpg",                     "sad"),
        ("170915-anger-screaming-stock.jpg", "anger"),
        ("scared.png",                      "fear"),
        ("guyinpain.jpg",                   "pain"),
        ("disgust.jpg",                     "disgust"),
        ("angy guy.jpg",                    "anger"),
        ("smiling-woman.jpg",               "happy"),
        ("disgusting-kid.jpg",              "disgust"),
        ("sacred-guy.jpg",                  "fear"),
    ]

    results = []
    for i, (filename, true_label) in enumerate(test_image_files, start=1):
        filepath = os.path.join(TEST_IMAGES_DIR, filename)

        img_100 = load_image_for_model(filepath, (100, 100))
        img_300 = load_image_for_model(filepath, (300, 300))

        probs_cnn2, pred_cnn2       = predict_emotion(cnn2, img_100)
        probs_eff,  pred_eff        = predict_emotion(efficientnet_model, img_300)

        print(f"\nImage {i} ({filename})")
        print(f"  True label        : {true_label}")
        print(f"  CNN 2 prediction  : {pred_cnn2}  {probs_cnn2}")
        print(f"  EfficientNet pred : {pred_eff}  {probs_eff}")

        results.append({
            "Image": filename,
            "True Label": true_label,
            "CNN 2 Prediction": pred_cnn2,
            "EfficientNet Prediction": pred_eff,
            "CNN 2 Correct": pred_cnn2 == true_label,
            "EfficientNet Correct": pred_eff == true_label
        })

    results_df = pd.DataFrame(results)
    print("\nInference Summary:")
    print(results_df.to_string(index=False))
    print(f"\nCNN 2 Accuracy on custom images       : {results_df['CNN 2 Correct'].sum()}/10")
    print(f"EfficientNet Accuracy on custom images : {results_df['EfficientNet Correct'].sum()}/10")
