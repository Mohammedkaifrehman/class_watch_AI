#!/usr/bin/env python3
"""
Quick test to verify the model fix
"""

import cv2
import os
import numpy as np
from PIL import Image
from config import BASE_DIR, TRAINER_YML, TRAINING_IMAGES_DIR

# Load the model
if os.path.exists(TRAINER_YML):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_YML)
    print("Model loaded")
else:
    print("Model not found")
    exit(1)

# Test on Kaif.20100030.1.jpg
test_image_path = os.path.join(TRAINING_IMAGES_DIR, 'Kaif.20100030.1.jpg')
if not os.path.exists(test_image_path):
    print("Test image not found")
    exit(1)

# Process the image
pil_image = Image.open(test_image_path).convert('L')
image_np = np.array(pil_image, 'uint8')

# Detect face
detector = cv2.CascadeClassifier(os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml'))
faces = detector.detectMultiScale(image_np, 1.3, 5)

if len(faces) > 0:
    x, y, w, h = faces[0]
    face_region = image_np[y:y+h, x:x+w]
    face_region = cv2.resize(face_region, (100, 100))

    # Predict
    predicted_id, confidence = recognizer.predict(face_region)

    print(f"Predicted ID: {predicted_id}")
    print(f"Confidence: {confidence}")
    print(f"Expected ID: 20100030")
else:
    print("No face detected")
