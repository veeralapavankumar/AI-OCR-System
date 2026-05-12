"""
Utility functions for document detection, perspective correction, and text saving.
"""
import cv2
import numpy as np
from datetime import datetime
def detect_document(frame: np.ndarray):
    """
    Detect document edges in a camera frame using Canny + contour detection.
    Returns:
        Sorted corner points (4x2 array) or None if no document found.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Dilate to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Find largest quadrilateral contour
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in contours[:5]:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 2000:
            return order_points(approx.reshape(4, 2))
    return None
def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]     # Top-left
    rect[2] = pts[np.argmax(s)]     # Bottom-right
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]     # Top-right
    rect[3] = pts[np.argmax(d)]     # Bottom-left
    return rect
def perspective_transform(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Apply perspective warp to extract document from frame.
    Args:
        frame: Original camera frame
        pts: 4 corner points from detect_document()
    Returns:
        Warped top-down view of the document
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    # Compute output dimensions
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))
    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(frame, M, (max_width, max_height))
    return warped
def draw_document_contour(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Draw detected document outline on frame."""
    overlay = frame.copy()
    pts_int = pts.astype(int)
    cv2.polylines(overlay, [pts_int], True, (0, 255, 0), 3)
    for point in pts_int:
        cv2.circle(overlay, tuple(point), 8, (0, 0, 255), -1)
    return overlay
def save_text(text: str, output_path: str = None) -> str:
    """Save extracted text to a .txt file."""
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"ocr_output_{timestamp}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Text saved to {output_path}")
    return output_path
