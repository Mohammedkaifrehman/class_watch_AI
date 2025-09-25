#!/usr/bin/env python3
"""
Simple model retraining with consistent preprocessing
"""
import cv2
import numpy as np
import os
from PIL import Image
import glob

from config import BASE_DIR, TRAINER_YML, TRAINING_IMAGES_DIR, TRAINING_LABEL_DIR, HAAR_CASCADE_PATH

def simple_retrain():
    """Retrain model with simple consistent preprocessing"""
    print("🔧 Simple model retraining...")

    # Check training images
    image_files = glob.glob(os.path.join(TRAINING_IMAGES_DIR, "*.jpg"))
    print(f"📊 Found {len(image_files)} training images")

    if len(image_files) < 5:
        print("❌ Not enough training images")
        return False

    # Initialize face detector
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    faces = []
    labels = []

    print("🔍 Processing training images...")
    for image_path in image_files:
        try:
            # Load image with consistent preprocessing (same as automatic_attendance)
            pil_img = Image.open(image_path).convert('L')  # Grayscale
            img_np = np.array(pil_img, 'uint8')

            # Extract ID from filename
            filename = os.path.basename(image_path)
            parts = filename.split('.')
            if len(parts) >= 2:
                label = int(parts[1])

                # Detect faces (same as automatic_attendance)
                detected_faces = face_cascade.detectMultiScale(
                    img_np,
                    scaleFactor=1.1,
                    minNeighbors=3,
                    minSize=(30, 30),
                    maxSize=(200, 200),
                    flags=cv2.CASCADE_SCALE_IMAGE
                )

                for (x, y, w, h) in detected_faces:
                    if w < 30 or h < 30:
                        continue

                    # Extract face ROI
                    face_roi = img_np[y:y+h, x:x+w]

                    # Apply SAME preprocessing as automatic_attendance does during recognition
                    processed_face = cv2.resize(face_roi, (200, 200), interpolation=cv2.INTER_LANCZOS4)
                    processed_face = cv2.equalizeHist(processed_face)

                    faces.append(processed_face)
                    labels.append(label)

        except Exception as e:
            print(f"⚠️ Error processing {os.path.basename(image_path)}: {e}")
            continue

    print(f"📊 Processed {len(faces)} faces from {len(set(labels))} students")

    if len(faces) < 5:
        print("❌ Not enough valid face samples")
        return False

    # Convert to arrays and train
    faces_array = np.array(faces, dtype=np.uint8)
    labels_array = np.array(labels, dtype=np.int32)

    print("🏋️ Training LBPH recognizer...")
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=50.0
    )

    recognizer.train(faces_array, labels_array)
    print("✅ Model trained")

    # Test the model
    correct = 0
    total = min(len(faces), 10)

    print("🧪 Testing model...")
    for i in range(total):
        pred_id, confidence = recognizer.predict(faces_array[i])
        expected = labels_array[i]

        if i < 3:  # Show first few
            print(f"   Test {i+1}: Expected={expected}, Predicted={pred_id}, Confidence={confidence:.1f}")

        if pred_id == expected:
            correct += 1

    accuracy = (correct / total) * 100
    print(f"📊 Self-test accuracy: {accuracy:.1f}%")

    # Save model
    os.makedirs(TRAINING_LABEL_DIR, exist_ok=True)
    recognizer.save(TRAINER_YML)
    print(f"💾 Model saved to {TRAINER_YML}")

    return accuracy >= 50.0

if __name__ == "__main__":
    simple_retrain()
