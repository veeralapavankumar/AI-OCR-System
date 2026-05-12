"""
Training script for CRNN + CTC OCR model.
Usage:
  1. Upload IAM dataset or mount Google Drive with dataset
  2. Run this script
  3. Download saved model/ocr_model.h5
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, backend as K
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
# ── Configuration ──────────────────────────────────────────────────────────────
IMG_WIDTH = 128
IMG_HEIGHT = 32
MAX_LABEL_LENGTH = 32
BATCH_SIZE = 64
EPOCHS = 10
TRAIN_SPLIT = 0.9
# Character set (lowercase + digits + common punctuation + space)
CHARACTERS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?'-")
NUM_CLASSES = len(CHARACTERS) + 1  # +1 blank for CTC, +1 for unknown
char_to_idx = {c: i for i, c in enumerate(CHARACTERS)}  # 0 reserved for CTC blank
idx_to_char = {i + 1: c for i, c in enumerate(CHARACTERS)}
idx_to_char[0] = ""  # CTC blank
# ── Data Loading (IAM Dataset) ────────────────────────────────────────────────
def load_iam_dataset(iam_words_path: str, iam_images_dir: str):
    samples = []
    with open(iam_words_path, "r") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split(" ")
            if len(parts) < 9:
                continue
            status = parts[1]
            if status == "err":
                continue
            word_id = parts[0]
            label = parts[-1]

            if len(label) > MAX_LABEL_LENGTH:
                continue
            # Build image path: a01-000u-00-00 -> a01/a01-000u/a01-000u-00-00.png
            path_parts = word_id.split("-")
            folder1 = path_parts[0]
            folder2 = f"{path_parts[0]}-{path_parts[1]}"
            img_path = os.path.join(iam_images_dir, folder1, folder2, f"{word_id}.png")
            if os.path.exists(img_path):
                samples.append((img_path, label))
    return samples
def preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess a single image for model input."""
    import cv2
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
    # Resize maintaining aspect ratio
    h, w = img.shape
    ratio = IMG_HEIGHT / h
    new_w = min(int(w * ratio), IMG_WIDTH)
    img = cv2.resize(img, (new_w, IMG_HEIGHT))
    # Pad to fixed width
    padded = np.ones((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8) * 255
    padded[:, :new_w] = img
    # Normalize
    padded = padded.astype(np.float32) / 255.0
    padded = np.expand_dims(padded, axis=-1)
    return padded
def encode_label(label: str):
    encoded = []
    for c in label:
        if c in char_to_idx:
            encoded.append(char_to_idx[c])
        else:
            encoded.append(len(CHARACTERS))  # unknown token
    return encoded
# ── Dataset Generator ─────────────────────────────────────────────────────────
class OCRDataGenerator(keras.utils.Sequence):
    def __init__(self, samples, batch_size=BATCH_SIZE, shuffle=True):
        self.samples = samples
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(samples))
        if shuffle:
            np.random.shuffle(self.indices)
    def __len__(self):
        return len(self.samples) // self.batch_size
    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_samples = [self.samples[i] for i in batch_indices]
        images = np.zeros((self.batch_size, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
        labels = np.ones((self.batch_size, MAX_LABEL_LENGTH), dtype=np.int32) * -1
        input_lengths = np.zeros((self.batch_size, 1), dtype=np.int32)
        label_lengths = np.zeros((self.batch_size, 1), dtype=np.int32)
        for i, (img_path, label_text) in enumerate(batch_samples):
            images[i] = preprocess_image(img_path)
            encoded = encode_label(label_text)[:MAX_LABEL_LENGTH]
            labels[i, :len(encoded)] = encoded
            input_lengths[i] = y_pred_length = 32  # After CNN downsampling
            label_lengths[i] = len(encoded)
        inputs = {
            "image": images,
            "label": labels,
            "input_length": input_lengths,
            "label_length": label_lengths,
        }
        outputs = np.zeros((self.batch_size,))  # Dummy (CTC loss computed in layer)
        return inputs, outputs
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
# ── CRNN Model ────────────────────────────────────────────────────────────────
class CTCLayer(layers.Layer):
    """Custom CTC loss layer."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loss_fn = keras.backend.ctc_batch_cost
    def call(self, y_true, y_pred, input_length, label_length):
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        return y_pred
def build_crnn_model():
    """Build CRNN + CTC model."""
    # Inputs
    input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")
    labels = layers.Input(shape=(MAX_LABEL_LENGTH,), dtype="int32", name="label")
    input_length = layers.Input(shape=(1,), dtype="int32", name="input_length")
    label_length = layers.Input(shape=(1,), dtype="int32", name="label_length")
    # ── CNN Feature Extractor ──
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1")(input_img)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv4")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1), name="pool3")(x)
    x = layers.Conv2D(256, (3, 3), activation="relu", padding="same", name="conv5")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    # Reshape for RNN: (batch, time_steps, features)
    new_shape = (x.shape[1] * x.shape[2] if x.shape[1] and x.shape[2] else -1,)
    x = layers.Reshape(target_shape=(x.shape[2], x.shape[1] * x.shape[3] if x.shape[1] else 256))(x)
    # Simpler: flatten height into features, keep width as time
    x = layers.Permute((2, 1, 3))(layers.Reshape((x.shape[1], x.shape[2]))(x))
    # Actually, let's do this properly:
    # After CNN: shape is (batch, H/8, W/4, 256) approximately
    # We want (batch, W/4, H/8 * 256) — time steps along width
    # Rebuild properly
    input_img2 = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(input_img2)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)  # -> (16, 64, 32)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)  # -> (8, 32, 64)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1))(x)  # -> (4, 32, 128)
    x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)  # -> (4, 32, 256)
    # Reshape: collapse height into features, width = time steps
    # (batch, 4, 32, 256) -> (batch, 32, 4*256) = (batch, 32, 1024)
    x = layers.Reshape((32, 4 * 256))(x)
    # ── Bidirectional LSTM ──
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    # ── Dense + Softmax ──
    x = layers.Dense(NUM_CLASSES, activation="softmax", name="dense_output")(x)
    # CTC Loss Layer
    ctc_output = CTCLayer(name="ctc_loss")(labels, x, input_length, label_length)
    # Training model
    train_model = Model(
        inputs=[input_img2, labels, input_length, label_length],
        outputs=ctc_output,
        name="crnn_train",
    )
    # Inference model (no CTC layer)
    inference_model = Model(
        inputs=input_img2,
        outputs=x,
        name="crnn_inference",
    )
    return train_model, inference_model
def build_crnn():
    """Clean CRNN + CTC model build."""
    input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")
    labels = layers.Input(shape=(MAX_LABEL_LENGTH,), dtype="int32", name="label")
    input_length = layers.Input(shape=(1,), dtype="int32", name="input_length")
    label_length = layers.Input(shape=(1,), dtype="int32", name="label_length")
    # CNN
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
    # Reshape: (batch, H', W', C) -> (batch, W', H'*C)
    # After pooling: H=32/2/2/2=4, W=128/2/2=32, C=256
    x = layers.Reshape((32, 4 * 256))(x)
    # Bidirectional LSTM
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    # Output
    y_pred = layers.Dense(NUM_CLASSES, activation="softmax", name="dense_output")(x)
    # CTC
    ctc_out = CTCLayer(name="ctc_loss")(labels, y_pred, input_length, label_length)
    train_model = Model(inputs=[input_img, labels, input_length, label_length], outputs=ctc_out)
    inference_model = Model(inputs=input_img, outputs=y_pred)
    return train_model, inference_model
# ── Training ──────────────────────────────────────────────────────────────────
def clean_samples(samples):
    cleaned = []

    for img_path, label in samples:

        # skip if image missing
        if not os.path.exists(img_path):
            continue

        # skip very long words
        if len(label) > MAX_LABEL_LENGTH:
            continue

        # skip unsupported characters
        if any(c not in CHARACTERS for c in label):
            continue

        cleaned.append((img_path, label))

    return cleaned
def train(iam_words_path: str, iam_images_dir: str, output_dir: str = "model"):

    os.makedirs(output_dir, exist_ok=True)

    print("Loading IAM dataset...")
    samples = load_iam_dataset(IAM_WORDS_TXT, IAM_IMAGES_DIR)

    samples = clean_samples(samples)

    print("Clean samples:", len(samples))
    samples = samples[:20000]
    print(f"Total samples: {len(samples)}")
    # Split
    np.random.shuffle(samples)
    split = int(len(samples) * TRAIN_SPLIT)
    train_samples = samples[:split]
    val_samples = samples[split:]
    train_gen = OCRDataGenerator(train_samples, BATCH_SIZE)
    val_gen = OCRDataGenerator(val_samples, BATCH_SIZE, shuffle=False)
    print("Building model...")
    train_model, inference_model = build_crnn()
    train_model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
    train_model.summary()
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
        keras.callbacks.ModelCheckpoint(
          os.path.join(output_dir, "best_model.weights.h5"),
          save_best_only=True,
          save_weights_only=True,
        )
    ]
    print("Training...")
    history = train_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    # Save inference model
    os.makedirs(output_dir, exist_ok=True)
    inference_model.save_weights(os.path.join(output_dir, "ocr_model.weights.h5"))
    inference_model.save(os.path.join(output_dir, "ocr_model.h5"))
    print(f"Model saved to {output_dir}/ocr_model.h5")
    # Save character mapping

    import json
    with open(os.path.join(output_dir, "char_map.json"), "w") as f:
        json.dump({"char_to_idx": char_to_idx, "idx_to_char": {str(k): v for k, v in idx_to_char.items()}}, f)
    # Plot training history
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"], label="Train Loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("CTC Loss")
    plt.legend()
    plt.title("Training History")
    plt.savefig(os.path.join(output_dir, "training_history.png"))
    plt.show()
    return inference_model
# ── Evaluation ────────────────────────────────────────────────────────────────
def greedy_decode(pred: np.ndarray) -> str:
    """Greedy CTC decoding."""
    argmax = np.argmax(pred, axis=-1)
    decoded = []
    prev = -1
    for idx in argmax:
        if idx != 0 and idx != prev:  # Skip blank and repeated
            if idx in idx_to_char:
                decoded.append(idx_to_char[idx])
        prev = idx
    return "".join(decoded)
def evaluate(inference_model, samples, num_samples=100):
    """Evaluate CAR and WAR on sample data."""
    correct_chars = 0
    total_chars = 0
    correct_words = 0
    total_words = 0
    test_samples = samples[:num_samples]
    for img_path, label in test_samples:
        img = preprocess_image(img_path)
        img = np.expand_dims(img, axis=0)
        pred = inference_model.predict(img, verbose=0)[0]
        decoded = greedy_decode(pred)
        # Character accuracy
        for i in range(min(len(decoded), len(label))):
            if decoded[i] == label[i]:
                correct_chars += 1
        total_chars += max(len(decoded), len(label))
        # Word accuracy
        if decoded.strip() == label.strip():
            correct_words += 1
        total_words += 1
    car = correct_chars / total_chars if total_chars > 0 else 0
    war = correct_words / total_words if total_words > 0 else 0
    print(f"Character Accuracy Rate (CAR): {car:.4f}")
    print(f"Word Accuracy Rate (WAR): {war:.4f}")
    return car, war
# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Update these paths for your environment
    IAM_WORDS_TXT = "/content/iam_words/words.txt"
    IAM_IMAGES_DIR = "/content/iam_words/words"
    OUTPUT_DIR = "model"
    model = train(IAM_WORDS_TXT, IAM_IMAGES_DIR, OUTPUT_DIR)
