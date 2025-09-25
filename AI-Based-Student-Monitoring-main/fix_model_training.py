#!/usr/bin/env python3
"""
Fix script to retrain the model with consistent preprocessing
"""
import cv2
import numpy as np
import os
from config import BASE_DIR, TRAINING_IMAGES_DIR, TRAINER_YML, TRAINING_LABEL_DIR
from main import getImagesAndLabels

def retrain_model_consistently():
    """Retrain the model with the same preprocessing used in prediction"""
    print("🔧 Retraining model with consistent preprocessing...")

    # Load training data using existing function
    try:
        faces, Ids = getImagesAndLabels(TRAINING_IMAGES_DIR)
        if len(faces) == 0:
            print("❌ No training images found.")
            return False
    except Exception as e:
        print(f"❌ Error loading training data: {e}")
        return False

    print(f"📊 Loaded {len(faces)} face samples from {len(set(Ids))} students")

    # Convert to numpy arrays
    faces_array = np.array(faces, dtype=np.uint8)
    ids_array = np.array(Ids, dtype=np.int32)

    # Create recognizer with same parameters as original training
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8,
        threshold=50.0
    )

    # Train the model
    print("🏋️ Training model...")
    recognizer.train(faces_array, ids_array)
    print("✅ Model trained successfully")

    # Test the model immediately after training on training data
    print("🧪 Testing model on training data...")
    correct_predictions = 0
    total_tests = min(len(faces), 20)  # Test on up to 20 samples

    for i in range(total_tests):
        test_face = faces_array[i]
        actual_id = ids_array[i]

        # Predict using SAME preprocessing as done in automatic_attendance
        try:
            pred_id, confidence = recognizer.predict(test_face)

            # Debug first few predictions
            if i < 5:
                print(f"   Sample {i+1}: Expected={actual_id}, Predicted={pred_id}, Confidence={confidence:.1f}")

            if pred_id == actual_id:
                correct_predictions += 1

        except Exception as e:
            print(f"❌ Prediction error on sample {i+1}: {e}")

    accuracy = (correct_predictions / total_tests) * 100
    print(f"📊 Self-test accuracy: {accuracy:.1f}% ({correct_predictions}/{total_tests})")

    if accuracy < 50.0:
        print("⚠️ Warning: Model accuracy is very low. This indicates problems with training data or preprocessing.")
    else:
        print("✅ Model accuracy looks reasonable")

    # Save the model
    try:
        os.makedirs(TRAINING_LABEL_DIR, exist_ok=True)
        recognizer.save(TRAINER_YML)
        print(f"💾 Model saved to {TRAINER_YML}")

        # Verify model can be loaded back
        test_recognizer = cv2.face.LBPHFaceRecognizer_create()
        test_recognizer.read(TRAINER_YML)
        print("✅ Model verification successful - can load and be used")

    except Exception as e:
        print(f"❌ Error saving model: {e}")
        return False

    print("🎯 Model retraining completed!")
    return accuracy >= 50.0

if __name__ == "__main__":
    success = retrain_model_consistently()
    if success:
        print("✅ Model retraining was successful")
    else:
        print("❌ Model retraining failed")
