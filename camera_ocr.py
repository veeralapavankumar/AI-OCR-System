"""
Real-time camera OCR module.
Captures webcam feed, detects documents, and runs OCR.
"""
import cv2
import numpy as np
from easyocr_reader import extract_text_easyocr
from preprocessing import preprocess_for_model, enhance_contrast, segment_words
from utils import detect_document, perspective_transform, draw_document_contour, save_text
class CameraOCR:
    def __init__(self, model_dir: str = "model", camera_id: int = 0):
        print("Initializing EasyOCR...")
        self.camera_id = camera_id
        self.extracted_text = ""
        self.is_scanning = False
        #auto capture
        self.last_doc_pts = None
        self.stable_frames = 0
        self.auto_scan_threshold = 20   # number of stable frames before capture
    def run(self):
        """Main camera loop with real-time OCR."""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print("Error: Cannot access webcam")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("\n=== Camera OCR Ready ===")
        print("Controls:")
        print("  SPACE  - Scan detected document")
        print("  S      - Save extracted text to file")
        print("  C      - Clear extracted text")
        print("  Q/ESC  - Quit")
        print("========================\n")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read frame")
                break
            display = frame.copy()
            # Detect document edges
            # Improve edge detection for document detection
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray_frame, (5,5), 0)

            doc_pts = detect_document(frame)
            # check if document is stable
            if doc_pts is not None:

                if self.last_doc_pts is not None:
                    diff = np.linalg.norm(doc_pts - self.last_doc_pts)

                    if diff < 20:
                        self.stable_frames += 1
                    else:
                        self.stable_frames = 0
                else:
                    self.stable_frames = 0

                self.last_doc_pts = doc_pts

            else:
                self.stable_frames = 0
                self.last_doc_pts = None
            if doc_pts is not None:
                display = draw_document_contour(display, doc_pts)
                cv2.putText(
                    display,
                    f"Stability: {self.stable_frames}/{self.auto_scan_threshold}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,255),
                    2
                )
            else:
                cv2.putText(display, "No document detected",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            # Show extracted text
            if self.extracted_text:
                y_offset = 60
                for i, line in enumerate(self.extracted_text.split("\n")[:10]):
                    cv2.putText(display, line[:80], (10, y_offset + i * 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            h, w, _ = display.shape
            cv2.rectangle(display,
              (int(w*0.15), int(h*0.15)),
              (int(w*0.85), int(h*0.85)),
              (200,200,200), 2)
            cv2.imshow("Camera OCR", display)
            key = cv2.waitKey(1) & 0xFF
            # manual scan
            if key == ord(" ") and doc_pts is not None:
                self._scan_document(frame, doc_pts)

            # auto scan
            elif doc_pts is not None and self.stable_frames > self.auto_scan_threshold:
                print("Auto scanning document...")
                self._scan_document(frame, doc_pts)
                self.stable_frames = 0
            elif key == ord("s"):
                if self.extracted_text:
                    path = save_text(self.extracted_text)
                    print(f"Saved to {path}")
                else:
                    print("No text to save")
            elif key == ord("c"):
                self.extracted_text = ""
                print("Text cleared")
            elif key == ord("q") or key == 27:  # Q or ESC
                break
        cap.release()
        cv2.destroyAllWindows()
    def _scan_document(self, frame: np.ndarray, doc_pts: np.ndarray):
        """Extract and OCR a detected document."""
        print("\nScanning document...")
        # Perspective correction
        warped = perspective_transform(frame, doc_pts)
        # Enhance
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        # Increase contrast
        enhanced = enhance_contrast(gray)

        # Sharpen image (helps OCR)
        kernel = np.array([[0,-1,0],
                        [-1,5,-1],
                        [0,-1,0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        # Segment into word regions
        boxes = segment_words(enhanced)
        if not boxes:
            # No segmentation — try full image
            text = extract_text_easyocr(enhanced)
            self.extracted_text = text
            print(f"Extracted: {text}")
            return
        # OCR each word
        words = []
        for (x, y, w, h) in boxes:
            word_img = enhanced[y:y + h, x:x + w]
            word_text = extract_text_easyocr(word_img)
            if word_text.strip():
                words.append(word_text)
        self.extracted_text = " ".join(words)
        print(f"Extracted: {self.extracted_text}")
        # Show warped document
        cv2.imshow("Scanned Document", warped)
if __name__ == "__main__":
    ocr = CameraOCR(model_dir="model", camera_id=0)
    ocr.run()