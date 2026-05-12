"""
OCR inference module — run predictions on preprocessed images.
"""
import numpy as np
from preprocessing import preprocess_for_model
def greedy_decode(prediction: np.ndarray, idx_to_char: dict) -> str:
    """
    Greedy CTC decoding: pick argmax at each timestep,
    collapse repeats and remove blanks.
    """
    argmax_indices = np.argmax(prediction, axis=-1)
    decoded = []
    prev = -1
    for idx in argmax_indices:
        if idx != 0 and idx != prev:
            char = idx_to_char.get(idx, "")
            if char:
                decoded.append(char)
        prev = idx
    return "".join(decoded)
def predict_text(model, image: np.ndarray, idx_to_char: dict) -> str:
    """
    Run OCR on a single image.
    Args:
        model: Loaded Keras inference model
        image: Raw image (BGR or grayscale)
        idx_to_char: Index-to-character mapping
    Returns:
        Decoded text string
    """
    preprocessed = preprocess_for_model(image)
    prediction = model.predict(preprocessed, verbose=0)[0]
    return greedy_decode(prediction, idx_to_char)
def predict_batch(model, images: list, idx_to_char: dict) -> list:
    """
    Run OCR on a batch of images.
    Args:
        model: Loaded Keras inference model
        images: List of raw images
        idx_to_char: Index-to-character mapping
    Returns:
        List of decoded text strings
    """
    batch = np.concatenate([preprocess_for_model(img) for img in images], axis=0)
    predictions = model.predict(batch, verbose=0)
    return [greedy_decode(pred, idx_to_char) for pred in predictions]
