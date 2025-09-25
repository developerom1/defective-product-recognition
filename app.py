import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

def detect_defects(original_img, defective_img):
    # Resize images to the same size if they differ
    if original_img.shape != defective_img.shape:
        defective_img = cv2.resize(defective_img, (original_img.shape[1], original_img.shape[0]))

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

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def generate_defect_description():
    if not OPENAI_API_KEY:
        return "OpenAI API key not found. Please set it in the .env file."
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = (
            "You are an expert in product quality inspection. "
            "Given an image comparison between an original and a defective product, "
            "describe the visible defects in the defective product in detail."
        )
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.7,
        )
        content = response.choices[0].message.content
        if content:
            description = content.strip()
        else:
            description = "No description generated."
        return description
    except Exception as e:
        return f"Error generating description: {e}"

st.title("Defective Product Recognition Demo")

st.write("Upload an original image and a defective image to detect defects.")

original_file = st.file_uploader("Upload Original Image", type=["jpg", "png", "jpeg"])
defective_file = st.file_uploader("Upload Defective Image", type=["jpg", "png", "jpeg"])

if original_file and defective_file:
    # Load images
    original_img = Image.open(original_file)
    defective_img = Image.open(defective_file)

    # Convert to numpy arrays
    original_np = np.array(original_img)
    defective_np = np.array(defective_img)

    # Convert RGB to BGR for OpenCV
    if original_np.shape[2] == 3:
        original_np = cv2.cvtColor(original_np, cv2.COLOR_RGB2BGR)
    if defective_np.shape[2] == 3:
        defective_np = cv2.cvtColor(defective_np, cv2.COLOR_RGB2BGR)

    # Detect defects
    contours, thresh = detect_defects(original_np, defective_np)

    # Draw defects
    img_with_defects = draw_defects(defective_np, contours)

    # Convert back to RGB for display
    img_with_defects_rgb = cv2.cvtColor(img_with_defects, cv2.COLOR_BGR2RGB)

    # Display
    st.image(img_with_defects_rgb, caption="Defective Image with Highlighted Defects", use_container_width=True)

    # AI Description
    description = generate_defect_description()
    st.write("Defect Description from AI:")
    st.write(description)
