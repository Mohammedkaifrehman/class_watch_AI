#!/usr/bin/env python3
"""
Enhanced Training Script for Large Image Datasets
Optimized for training with 400+ images efficiently
"""

import cv2
import os
import numpy as np
from PIL import Image
import time
import psutil
import gc
from config import BASE_DIR, get_db_connection

# Configuration
TRAINING_IMAGES_DIR = os.path.join(BASE_DIR, 'TrainingImages')
TRAINING_LABEL_DIR = os.path.join(BASE_DIR, 'TrainingImageLabel')
HAAR_PATH = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')
TRAINNER_YML = os.path.join(TRAINING_LABEL_DIR, 'trainer.yml')

# Training parameters
BATCH_SIZE = 50  # Process images in batches to manage memory
MIN_IMAGES_PER_STUDENT = 10  # Minimum images needed per student
MAX_IMAGES_PER_STUDENT = 500  # Maximum images to process per student

def ensure_directories():
    """Ensure all required directories exist"""
    for directory in [TRAINING_IMAGES_DIR, TRAINING_LABEL_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            print(f"✅ Created directory: {directory}")

def get_system_info():
    """Get system information for training optimization"""
    print("\n🖥️  SYSTEM INFORMATION:")
    print("-" * 30)

    # Memory information
    memory = psutil.virtual_memory()
    print(f"💾 Total RAM: {memory.total / (1024**3):.1f} GB")
    print(f"💾 Available RAM: {memory.available / (1024**3):.1f} GB")

    # CPU information
    print(f"🖥️  CPU Cores: {psutil.cpu_count()}")
    print(f"🖥️  CPU Usage: {psutil.cpu_percent()}%")

    # Storage information
    disk = psutil.disk_usage(TRAINING_IMAGES_DIR)
    print(f"💿 Disk Space: {disk.free / (1024**3):.1f} GB free")

    return memory.available

def analyze_training_data():
    """Analyze the training dataset before training"""
    print("\n📊 ANALYZING TRAINING DATA:")
    print("-" * 30)

    if not os.path.exists(TRAINING_IMAGES_DIR):
        print("❌ TrainingImages directory not found")
        return False

    # Get all training images
    all_images = [f for f in os.listdir(TRAINING_IMAGES_DIR) if f.endswith('.jpg')]

    if not all_images:
        print("❌ No training images found")
        return False

    print(f"📸 Total images found: {len(all_images)}")

    # Group by student
    students = {}
    problematic_images = []

    for img in all_images:
        try:
            parts = img.split('.')
            if len(parts) >= 3:
                name = parts[0]
                enrollment = parts[1]
                student_key = f"{name} ({enrollment})"

                if student_key not in students:
                    students[student_key] = []
                students[student_key].append(img)
            else:
                problematic_images.append(img)
        except Exception as e:
            problematic_images.append(img)
            print(f"⚠️  Problematic image: {img} - {e}")

    if problematic_images:
        print(f"⚠️  Found {len(problematic_images)} problematic images")

    print(f"👥 Total students: {len(students)}")
    print("\n📋 Images per student:")

    valid_students = 0
    total_valid_images = 0

    for student, images in sorted(students.items()):
        image_count = len(images)
        if image_count >= MIN_IMAGES_PER_STUDENT:
            status = "✅ Ready" if image_count >= 70 else "⚠️  Low"
            print(f"   {student}: {image_count} images - {status}")
            valid_students += 1
            total_valid_images += image_count
        else:
            print(f"   {student}: {image_count} images - ❌ Insufficient (need {MIN_IMAGES_PER_STUDENT}+)")

    print(f"\n📈 Valid students for training: {valid_students}")
    print(f"📈 Total valid images: {total_valid_images}")

    if valid_students == 0:
        print("❌ No students have sufficient images for training")
        return False

    if total_valid_images > 1000:
        print("⚠️  Large dataset detected - training may take longer")

    return True

def load_images_in_batches(image_paths, batch_size=BATCH_SIZE):
    """Load images in batches to manage memory efficiently"""
    faces = []
    ids = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        batch_faces = []
        batch_ids = []

        for image_path in batch_paths:
            try:
                # Load and process image
                pil_image = Image.open(image_path).convert('L')
                image_np = np.array(pil_image, 'uint8')

                # Extract student ID from filename
                student_id = int(image_path.split('.')[1])

                # Detect faces
                detector = cv2.CascadeClassifier(HAAR_PATH)
                detected_faces = detector.detectMultiScale(image_np, 1.3, 5)

                # Use the largest face or first face detected
                if len(detected_faces) > 0:
                    x, y, w, h = detected_faces[0]  # Use first detected face
                    face_region = image_np[y:y+h, x:x+w]
                    # Resize to standard size for consistent training
                    face_region = cv2.resize(face_region, (100, 100))
                    batch_faces.append(face_region)
                    batch_ids.append(student_id)

            except Exception as e:
                print(f"⚠️  Error processing {image_path}: {e}")
                continue

        # Add batch to main lists
        faces.extend(batch_faces)
        ids.extend(batch_ids)

        # Memory management
        if len(faces) % 100 == 0:
            print(f"   📸 Processed {len(faces)} faces so far...")

    return faces, ids

def train_model():
    """Train the face recognition model with optimized memory usage"""
    print("\n🤖 STARTING ENHANCED MODEL TRAINING:")
    print("-" * 40)

    # Check if we have enough data
    if not analyze_training_data():
        return False

    # Get all training images
    all_images = [os.path.join(TRAINING_IMAGES_DIR, f)
                  for f in os.listdir(TRAINING_IMAGES_DIR)
                  if f.endswith('.jpg')]

    if not all_images:
        print("❌ No images found for training")
        return False

    print(f"\n📚 Loading {len(all_images)} images for training...")

    # Load images in batches
    start_time = time.time()
    faces, ids = load_images_in_batches(all_images)

    if not faces or not ids:
        print("❌ No valid faces found in training images")
        return False

    print("\n✅ Image loading completed!")
    print(f"📊 Total faces extracted: {len(faces)}")
    print(f"👥 Unique student IDs: {len(set(ids))}")

    # Convert to numpy arrays
    print("\n🔄 Preparing training data...")
    faces_array = np.array(faces)
    ids_array = np.array(ids)

    print(f"📏 Face data shape: {faces_array.shape}")
    print(f"📏 ID data shape: {ids_array.shape}")

    # Initialize face recognizer
    print("\n🧠 Initializing face recognizer...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # Training parameters for better accuracy
    recognizer.setThreshold(50.0)  # Lower threshold for better recognition

    print("🎯 Starting model training...")
    print("⏱️  This may take several minutes for large datasets...")

    try:
        # Train the model
        recognizer.train(faces_array, ids_array)

        # Save the trained model
        print("\n💾 Saving trained model...")
        recognizer.save(TRAINNER_YML)

        # Calculate training time
        training_time = time.time() - start_time
        print("\n✅ MODEL TRAINING COMPLETED!")
        print(f"⏱️  Training time: {training_time:.2f} seconds")
        print(f"📁 Model saved to: {TRAINNER_YML}")

        # Training summary
        print("\n📊 TRAINING SUMMARY:")
        print("-" * 20)
        print(f"🎯 Total faces trained: {len(faces)}")
        print(f"👥 Students trained: {len(set(ids))}")
        print(f"📸 Average faces per student: {len(faces) / len(set(ids)):.1f}")
        print(f"💾 Model file size: {os.path.getsize(TRAINNER_YML) / 1024:.1f} KB")

        # Memory cleanup
        del faces_array, ids_array, faces, ids
        gc.collect()

        return True

    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False

def validate_model():
    """Validate the trained model with a quick test"""
    print("\n🔍 VALIDATING TRAINED MODEL:")
    print("-" * 30)

    if not os.path.exists(TRAINNER_YML):
        print("❌ No trained model found")
        return False

    try:
        # Load the trained model
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINNER_YML)

        # Test with a few random images
        test_images = [f for f in os.listdir(TRAINING_IMAGES_DIR)
                      if f.endswith('.jpg')][:5]  # Test first 5 images

        if not test_images:
            print("❌ No test images available")
            return False

        print(f"🧪 Testing model with {len(test_images)} sample images...")

        correct_predictions = 0

        for test_image in test_images:
            try:
                # Load and process test image
                image_path = os.path.join(TRAINING_IMAGES_DIR, test_image)
                pil_image = Image.open(image_path).convert('L')
                image_np = np.array(pil_image, 'uint8')

                # Extract expected ID from filename
                expected_id = int(test_image.split('.')[1])

                # Detect face
                detector = cv2.CascadeClassifier(HAAR_PATH)
                faces = detector.detectMultiScale(image_np, 1.3, 5)

                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    face_region = image_np[y:y+h, x:x+w]

                    # Get prediction
                    predicted_id, confidence = recognizer.predict(face_region)

                    if predicted_id == expected_id:
                        correct_predictions += 1
                        print(f"   ✅ {test_image}: ID {predicted_id} (confidence: {confidence:.1f})")
                    else:
                        print(f"   ❌ {test_image}: Expected {expected_id}, Got {predicted_id} (confidence: {confidence:.1f})")

            except Exception as e:
                print(f"   ⚠️  Error testing {test_image}: {e}")
                continue

        accuracy = (correct_predictions / len(test_images)) * 100
        print(f"\n📊 Validation accuracy: {accuracy:.1f}%")

        if accuracy >= 80:
            print("🎉 Model validation: EXCELLENT!")
        elif accuracy >= 60:
            print("👍 Model validation: GOOD")
        else:
            print("⚠️  Model validation: NEEDS IMPROVEMENT")

        return accuracy >= 60

    except Exception as e:
        print(f"❌ Model validation failed: {e}")
        return False

def main():
    """Main training function"""
    print("🚀 ENHANCED FACE RECOGNITION MODEL TRAINING")
    print("=" * 50)
    print("Optimized for large datasets (400+ images)")

    # Ensure directories exist
    ensure_directories()

    # Show system information
    available_memory = get_system_info()

    # Check if we have enough memory for large dataset
    if available_memory < 2 * (1024**3):  # Less than 2GB available
        print("⚠️  Warning: Low memory available. Consider closing other applications.")

    # Train the model
    if train_model():
        # Validate the model
        validate_model()

        print("\n🎯 TRAINING WORKFLOW COMPLETED!")
        print("\n📋 RECOMMENDATIONS:")
        print("   • Test the model with real-time recognition")
        print("   • Add more diverse training images if needed")
        print("   • Monitor accuracy and retrain periodically")
        print("   • Consider adding new students to the system")

        print("\n💡 TO TEST THE MODEL:")
        print("   • Run: python testing.py")
        print("   • Or use the GUI: python main.py")

    else:
        print("\n❌ Training failed. Please check your training images and try again.")

if __name__ == "__main__":
    main()
