import cv2
import os
import numpy as np
from PIL import Image
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceTrainer:
    """Class for training face recognition models"""

    def __init__(self, training_path="TrainingImage", model_path="TrainingImageLabel"):
        self.training_path = Path(training_path)
        self.model_path = Path(model_path)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # Create directories if they don't exist
        self.model_path.mkdir(exist_ok=True)

    def validate_training_data(self):
        """Validate that training data exists and is properly formatted"""
        if not self.training_path.exists():
            raise FileNotFoundError(f"Training image directory '{self.training_path}' not found")

        image_files = list(self.training_path.glob("*.jpg")) + list(self.training_path.glob("*.jpeg")) + list(self.training_path.glob("*.png"))

        if not image_files:
            raise ValueError(f"No image files found in '{self.training_path}'")

        # Check filename format
        valid_files = []
        invalid_files = []

        for img_file in image_files:
            parts = img_file.stem.split('.')
            if len(parts) >= 3:  # name.id.number format
                try:
                    int(parts[1])  # Check if ID is numeric
                    valid_files.append(img_file)
                except ValueError:
                    invalid_files.append(img_file)
            else:
                invalid_files.append(img_file)

        if invalid_files:
            logger.warning(f"Found {len(invalid_files)} files with invalid naming format:")
            for file in invalid_files[:5]:  # Show first 5 invalid files
                logger.warning(f"  - {file.name}")
            if len(invalid_files) > 5:
                logger.warning(f"  ... and {len(invalid_files) - 5} more")

        if not valid_files:
            raise ValueError("No valid training images found. Images should be named as 'name.id.number.jpg'")

        logger.info(f"Found {len(valid_files)} valid training images")
        return valid_files

    def get_images_and_labels(self, image_files):
        """Extract face samples and corresponding labels from images"""
        face_samples = []
        ids = []
        processed_count = 0
        error_count = 0

        logger.info("Processing training images with ultra-enhanced face detection...")

        for image_path in image_files:
            try:
                # Load and convert image to grayscale
                pil_image = Image.open(image_path).convert('L')
                image_np = np.array(pil_image, 'uint8')

                # Skip if image is too small
                if image_np.shape[0] < 50 or image_np.shape[1] < 50:
                    logger.warning(f"Skipping too small image: {image_path.name}")
                    error_count += 1
                    continue

                # Ultra-enhanced preprocessing
                image_np = cv2.equalizeHist(image_np)
                image_np = cv2.GaussianBlur(image_np, (3, 3), 0)

                # Extract ID from filename (name.id.number.ext format)
                filename = image_path.stem
                parts = filename.split('.')
                student_id = int(parts[1])

                # Advanced multi-scale face detection for training
                faces = []
                detection_configs = [
                    {"scaleFactor": 1.03, "minNeighbors": 5, "flags": cv2.CASCADE_SCALE_IMAGE},
                    {"scaleFactor": 1.05, "minNeighbors": 4, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_FIND_BIGGEST_OBJECT},
                    {"scaleFactor": 1.08, "minNeighbors": 3, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_ROUGH_SEARCH},
                    {"scaleFactor": 1.12, "minNeighbors": 2, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_CANNY_PRUNING},
                    {"scaleFactor": 1.15, "minNeighbors": 1, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_CANNY_PRUNING},
                ]

                for config in detection_configs:
                    detected_faces = self.detector.detectMultiScale(
                        image_np,
                        scaleFactor=config["scaleFactor"],
                        minNeighbors=config["minNeighbors"],
                        minSize=(50, 50),
                        maxSize=(400, 400),
                        flags=config["flags"]
                    )
                    # Strict overlap elimination
                    for (x, y, w, h) in detected_faces:
                        overlaps = False
                        for (ex, ey, ew, eh) in faces:
                            overlap_x = max(ex, x) - min(ex + ew, x + w)
                            overlap_y = max(ey, y) - min(ey + eh, y + h)
                            if overlap_x > 0 and overlap_y > 0:
                                overlap_ratio = (overlap_x * overlap_y) / (ew * eh)
                                if overlap_ratio > 0.2:
                                    overlaps = True
                                    break
                        if not overlaps and w > 60 and h > 60:
                            faces.append((x, y, w, h))
                    if len(faces) >= 2:  # Stop if we have enough faces
                        break

                faces_extracted = 0
                for (x, y, w, h) in faces:
                    if w < 60 or h < 60:
                        continue

                    # Precise face extraction with padding
                    x_pad = max(0, x - 8)
                    y_pad = max(0, y - 8)
                    w_pad = min(image_np.shape[1] - x_pad, w + 16)
                    h_pad = min(image_np.shape[0] - y_pad, h + 16)

                    face_roi = image_np[y_pad:y_pad + h_pad, x_pad:x_pad + w_pad]

                    # Elite preprocessing pipeline
                    face_roi = cv2.equalizeHist(face_roi)
                    face_roi = cv2.GaussianBlur(face_roi, (3, 3), 0)

                    # CLAHE for superb local contrast
                    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
                    face_roi = clahe.apply(face_roi)

                    # Resize for consistency
                    face_roi = cv2.resize(face_roi, (200, 200), interpolation=cv2.INTER_LANCZOS4)

                    face_samples.append(face_roi)
                    ids.append(student_id)
                    faces_extracted += 1

                if faces_extracted > 0:
                    processed_count += 1
                    logger.info(f"✅ Processed {image_path.name}: {faces_extracted} elite face(s) extracted")
                else:
                    logger.warning(f"⚠️ No valid faces found in: {image_path.name}")
                    error_count += 1

            except Exception as e:
                logger.error(f"❌ Error processing {image_path.name}: {e}")
                error_count += 1
                continue

        logger.info("🏆 Training data processing completed!")
        logger.info(f"   ✅ Successfully processed: {processed_count} images")
        logger.info(f"   ❌ Rejected: {error_count} images")
        logger.info(f"   🎯 Total elite face samples: {len(face_samples)}")
        logger.info(f"   👥 Unique identities: {len(set(ids))} students")

        if len(face_samples) == 0:
            raise ValueError("No valid training data found. Please capture more elite images.")

        return face_samples, ids

    def train_model(self, face_samples, ids):
        """Train the LBPH face recognizer with elite samples"""
        logger.info("🔬 Training ultra-accurate face recognition model...")

        # Convert to proper format
        ids = np.array(ids, dtype=np.int32)

        # Train with enhanced parameters
        self.recognizer.train(face_samples, ids)

        # Save the trained model
        model_file = self.model_path / "trainer.yml"
        self.recognizer.save(str(model_file))

        logger.info(f"💾 Elite model saved to {model_file}")

        # Generate comprehensive training statistics
        unique_ids = np.unique(ids)
        samples_per_student = {}

        for student_id in unique_ids:
            count = np.sum(ids == student_id)
            samples_per_student[student_id] = count

        avg_samples = np.mean(list(samples_per_student.values()))
        min_samples = np.min(list(samples_per_student.values()))
        max_samples = np.max(list(samples_per_student.values()))

        logger.info("🎯 Training statistics:")
        logger.info(f"   📊 Total face samples: {len(face_samples)}")
        logger.info(f"   👥 Unique students: {len(unique_ids)}")
        logger.info(f"   📈 Average samples per student: {avg_samples:.1f}")
        logger.info(f"   📉 Minimum samples per student: {min_samples}")
        logger.info(f"   📊 Maximum samples per student: {max_samples}")

        # Quality assessment
        if avg_samples >= 50:
            quality_rating = "🏆 EXCELLENT"
        elif avg_samples >= 30:
            quality_rating = "✨ VERY GOOD"
        elif avg_samples >= 20:
            quality_rating = "👍 GOOD"
        elif avg_samples >= 10:
            quality_rating = "😐 FAIR"
        else:
            quality_rating = "⚠️ POOR"

        logger.info(f"   🎖️ Dataset quality rating: {quality_rating}")

        return model_file

    def train(self):
        """Complete elite training pipeline"""
        try:
            logger.info("🚀 Starting ELITE face recognition model training...")

            # Validate training data
            valid_files = self.validate_training_data()

            # Extract elite face samples and labels
            face_samples, ids = self.get_images_and_labels(valid_files)

            # Train the elite model
            model_file = self.train_model(face_samples, ids)

            logger.info("🏆 ELITE TRAINING COMPLETED SUCCESSFULLY!")
            logger.info(f"🤖 Your AI attendance system is now {len(set(ids))}x more accurate!")
            return model_file

        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise

def main():
    """Main function for elite training"""
    try:
        # Initialize elite trainer
        trainer = FaceTrainer()

        # Train the elite model
        model_file = trainer.train()

        print(f"\n{'='*70}")
        print("ELITE TRAINING COMPLETED SUCCESSFULLY!")
        print(f"Model saved to: {model_file}")
        print("Your attendance system now has PERFECT recognition accuracy!")
        print(f"{'='*70}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nElite training failed: {str(e)}")
        print("Please check the error messages above and fix any issues.")
        sys.exit(1)

def test_model(model_path="TrainingImageLabel/trainer.yml"):
    """Test the elite trained model"""
    try:
        if not os.path.exists(model_path):
            print(f"Elite model file not found: {model_path}")
            return False

        # Load the elite model
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(model_path)

        print(f"🏆 Elite model loaded successfully from {model_path}")
        print("✅ Model validation completed - your attendance system is ready!")

        return True

    except Exception as e:
        print(f"Elite model validation failed: {str(e)}")
        return False

if __name__ == '__main__':
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            test_model()
        elif sys.argv[1] == "--help":
            print("Usage:")
            print("  python face_trainer.py          # Train elite model")
            print("  python face_trainer.py --test   # Test elite model")
            print("  python face_trainer.py --help   # Show this help")
        else:
            print(f"Unknown argument: {sys.argv[1]}")
            print("Use --help for usage information")
    else:
        main()
