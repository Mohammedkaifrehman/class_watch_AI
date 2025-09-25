#!/usr/bin/env python3
"""
Test script to verify model loading and prediction functionality
"""
import cv2
import numpy as np
import os

# Import configuration
from config import BASE_DIR, TRAINER_YML, TRAINING_IMAGES_DIR
from main import get_cached_student_data

def test_model_loading():
    """Test if the trained model can be loaded and used for prediction"""
    print("🔍 Testing model loading and prediction...")

    # Check if model file exists
    if not os.path.exists(TRAINER_YML):
        print(f"❌ Model file not found: {TRAINER_YML}")
        return False

    print("✅ Model file exists")

    # Try to create and load recognizer
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_YML)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False

    # Test prediction with training images
    print("🔍 Testing prediction with training images...")
    test_images = []

    # Get some training images to test
    if os.path.exists(TRAINING_IMAGES_DIR):
        import glob
        image_files = glob.glob(os.path.join(TRAINING_IMAGES_DIR, "*.jpg"))
        print(f"Found {len(image_files)} training images")

        # Load first few images for testing
        for img_path in image_files[:5]:  # Test with first 5 images
            try:
                img = cv2.imread(img_path, cv2.COLOR_BGR2GRAY)
                if img is not None:
                    # Extract filename to get expected ID
                    filename = os.path.basename(img_path)
                    parts = filename.split('.')
                    if len(parts) >= 2:
                        expected_id = int(parts[1])
                        test_images.append((img, expected_id, filename))
            except Exception as e:
                print(f"⚠️ Error loading {img_path}: {e}")
                continue

    print(f"Loaded {len(test_images)} test images")

    # Test predictions
    correct_predictions = 0
    total_predictions = 0

    for img, expected_id, filename in test_images:
        try:
            # Preprocess image (same as automatic_attendance function)
            processed_img = cv2.resize(img, (200, 200), interpolation=cv2.INTER_LANCZOS4)
            processed_img = cv2.equalizeHist(processed_img)

            # Make prediction
            predicted_id, confidence = recognizer.predict(processed_img)
            total_predictions += 1

            print(f"📊 {filename}: Expected={expected_id}, Predicted={predicted_id}, Confidence={confidence:.1f}")

            if predicted_id == expected_id:
                correct_predictions += 1

        except Exception as e:
            print(f"❌ Prediction error for {filename}: {e}")

    # Show results
    accuracy = 0.0
    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print(f"✅ Prediction test: {accuracy:.1f}% accuracy ({correct_predictions}/{total_predictions})")
    else:
        print("❌ No predictions could be made")

    # Get student lookup
    print("🔍 Testing student lookup...")
    student_lookup = get_cached_student_data()
    if student_lookup:
        print(f"✅ Student lookup loaded: {len(student_lookup)} students")
        # Show first few students
        for i, (enrollment, name) in enumerate(list(student_lookup.items())[:3]):
            print(f"   {enrollment}: {name}")
        student_lookup_works = True
    else:
        print("❌ Student lookup failed")
        student_lookup_works = False

    # Overall assessment
    success = total_predictions > 0 and bool(accuracy >= 70.0) and student_lookup_works

    if success:
        print("✅ Model and student lookup are working correctly")
    else:
        print("❌ Issues detected with model or student lookup")

    return success

if __name__ == "__main__":
    test_model_loading()
