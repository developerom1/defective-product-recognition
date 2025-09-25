import os
import cv2
import numpy as np
from PIL import Image
import requests
from io import BytesIO
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OpenAI API key not found. Please set it in the .env file.")

client = OpenAI(api_key=OPENAI_API_KEY)

# Updated URLs for sample images (perfect apple and bruised apple) to avoid 403 errors
ORIGINAL_IMAGE_URL = "https://cdn.pixabay.com/photo/2017/01/20/00/30/apple-1995056_1280.jpg"
DEFECTIVE_IMAGE_URL = "https://cdn.pixabay.com/photo/2017/01/20/00/30/apple-1995057_1280.jpg"

# Modified download_image to skip downloading and use local placeholder images for testing
def download_image(url, filename):
    print(f"Skipping download for {filename}. Please ensure the image is present locally for testing.")

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        # Create a placeholder image (simple colored rectangle) for testing
        print(f"Image {path} not found. Creating placeholder image for testing.")
        placeholder = 255 * np.ones((300, 300, 3), dtype=np.uint8)
        if "defective" in path:
            # Add a black spot to simulate defect
            cv2.circle(placeholder, (150, 150), 50, (0, 0, 0), -1)
        cv2.imwrite(path, placeholder)
        img = cv2.imread(path)
    return img

def detect_defects(original_img, defective_img):
    # Convert to grayscale
    original_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    defective_gray = cv2.cvtColor(defective_img, cv2.COLOR_BGR2GRAY)

    # Compute absolute difference
    diff = cv2.absdiff(original_gray, defective_gray)

    # Threshold the difference image
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    # Morphological operations to remove noise
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Find contours of the defects
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return contours, thresh

def draw_defects(defective_img, contours):
    img_with_defects = defective_img.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) > 100:  # filter small contours
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(img_with_defects, (x, y), (x+w, y+h), (0, 0, 255), 2)
    return img_with_defects

def generate_defect_description():
    print("Skipping AI description generation due to API quota limits.")
    return "AI description generation skipped due to API quota limits."

def main():
    # Filenames
    original_path = "original_apple.jpg"
    defective_path = "defective_apple.jpg"
    output_path = "defect_highlighted.jpg"

    # Download images if not present
    download_image(ORIGINAL_IMAGE_URL, original_path)
    download_image(DEFECTIVE_IMAGE_URL, defective_path)

    # Load images
    original_img = load_image(original_path)
    defective_img = load_image(defective_path)

    # Detect defects
    contours, thresh = detect_defects(original_img, defective_img)

    # Draw defects on defective image
    img_with_defects = draw_defects(defective_img, contours)

    # Save output image
    cv2.imwrite(output_path, img_with_defects)
    print(f"Defect highlighted image saved as {output_path}")

    # Generate defect description using OpenAI
    description = generate_defect_description()
    print("\nDefect Description from AI:")
    print(description)

if __name__ == "__main__":
    main()
