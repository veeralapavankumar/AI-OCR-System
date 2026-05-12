"""
Model loading utilities for OCR inference.
"""
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
IMG_WIDTH = 128
IMG_HEIGHT = 32
# Default character set
CHARACTERS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?'-")
NUM_CLASSES = len(CHARACTERS) + 1
DEFAULT_IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARACTERS)}
DEFAULT_IDX_TO_CHAR[0] = ""
def build_inference_model():
    """Build the CRNN inference model (no CTC loss layer)."""
    input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")
    x = input_img
    for filters in [32, 64]:
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1))(x)
    x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Reshape((32, 4 * 256))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    y_pred = layers.Dense(NUM_CLASSES, activation="softmax", name="dense_output")(x)
    return keras.Model(inputs=input_img, outputs=y_pred, name="crnn_inference")
def load_model(model_dir: str = "model"):
    """
    Load trained OCR model and character mapping.
    Args:
        model_dir: Directory containing ocr_model.h5 and char_map.json
    Returns:
        (model, idx_to_char) tuple
    """
    model_path = os.path.join(model_dir, "ocr_model.h5")
    char_map_path = os.path.join(model_dir, "char_map.json")
    # Try loading full saved model first
    if os.path.exists(model_path):
        try:
            model = keras.models.load_model(model_path, compile=False)
            print(f"Loaded full model from {model_path}")
        except Exception:
            # Fall back to loading weights into architecture
            model = build_inference_model()
            weights_path = os.path.join(model_dir, "ocr_model.weights.h5")
            if os.path.exists(weights_path):
                model.load_weights(weights_path)
                print(f"Loaded weights from {weights_path}")
            else:
                model.load_weights(model_path)
                print(f"Loaded weights from {model_path}")
    else:
        raise FileNotFoundError(f"No model found at {model_path}")
    # Load character mapping
    idx_to_char = DEFAULT_IDX_TO_CHAR
    if os.path.exists(char_map_path):
        with open(char_map_path, "r") as f:
            data = json.load(f)
            idx_to_char = {int(k): v for k, v in data["idx_to_char"].items()}
        print("Loaded character mapping")
    return model, idx_to_char
