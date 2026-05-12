"""
Image preprocessing utilities for OCR pipeline.
"""
import cv2
import numpy as np
IMG_WIDTH = 128
IMG_HEIGHT = 32
def preprocess_for_model(image: np.ndarray) -> np.ndarray:
    """
    Preprocess a grayscale image for CRNN model input.
    Returns shape (1, 32, 128, 1) normalized float32 array.
    """

    # convert to grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # improve contrast
    image = enhance_contrast(image)

    # binarize text
    image = binarize(image)

    # correct skew
    image = deskew(image)

    h, w = image.shape

    ratio = IMG_HEIGHT / h
    new_w = min(int(w * ratio), IMG_WIDTH)

    resized = cv2.resize(image, (new_w, IMG_HEIGHT))

    # pad remaining width
    padded = np.ones((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8) * 255
    padded[:, :new_w] = resized

    # normalize
    normalized = padded.astype(np.float32) / 255.0

    return np.expand_dims(np.expand_dims(normalized, axis=-1), axis=0)
def binarize(image: np.ndarray) -> np.ndarray:
    """Apply adaptive thresholding for better text contrast."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
def deskew(image: np.ndarray) -> np.ndarray:
    """Correct slight rotation in text images."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    coords = np.column_stack(np.where(gray < 128))
    if len(coords) < 10:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE for contrast enhancement."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)
def segment_words(image: np.ndarray) -> list:
    """
    Segment a line/block image into individual word regions.
    Returns list of (x, y, w, h) bounding boxes.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Dilate horizontally to merge characters within words
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes.sort(key=lambda b: b[0])  # Sort left to right
    # Filter tiny boxes
    avg_h = np.mean([b[3] for b in boxes]) if boxes else 0
    boxes = [b for b in boxes if b[3] > avg_h * 0.3 and b[2] > 5]
    return boxes
