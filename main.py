"""
OCR System — Main Entry Point
Usage:
    python main.py              # Launch camera OCR
    python main.py --image PATH # OCR a single image file
    python main.py --help       # Show help
"""
import argparse
import sys
import os
from easyocr_reader import extract_text_easyocr
def main():
    parser = argparse.ArgumentParser(description="AI-Based Real-Time Camera OCR System (CRNN + CTC)")
    parser.add_argument("--image", type=str, help="Path to an image file for OCR (skip camera mode)")
    parser.add_argument("--model-dir", type=str, default="model", help="Directory containing ocr_model.h5")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID (default: 0)")
    parser.add_argument("--output", type=str, help="Output text file path")
    args = parser.parse_args()
    if args.image:
        # Single image mode
        import cv2
        from utils import save_text
        import cv2

        print(f"Processing image: {args.image}")

        img = cv2.imread(args.image)

        if img is None:
            print(f"Error: Cannot read image {args.image}")
            sys.exit(1)

        text = extract_text_easyocr(img)
        print(f"\nExtracted Text:\n{text}")
        if args.output:
            save_text(text, args.output)
    else:
        # Camera mode
        from camera_ocr import CameraOCR
        ocr = CameraOCR(model_dir=args.model_dir, camera_id=args.camera)
        ocr.run()
if __name__ == "__main__":
    main()
