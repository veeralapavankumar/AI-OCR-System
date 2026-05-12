import easyocr
import cv2

# initialize OCR reader
reader = easyocr.Reader(['en'], gpu=False)

def extract_text_easyocr(image):

    results = reader.readtext(image)

    extracted_text = ""

    for (bbox, text, prob) in results:
        extracted_text += text + " "

    return extracted_text.strip()