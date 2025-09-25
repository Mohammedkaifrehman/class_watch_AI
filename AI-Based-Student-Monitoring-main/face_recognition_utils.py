"""
Face recognition utilities for AI-Based Student Monitoring System
"""
import os
import cv2
import numpy as np
from PIL import Image
import time
import datetime
import logging
from typing import List, Tuple, Optional, Dict
from config import TRAINING_IMAGES_DIR, TRAINING_LABEL_DIR, TRAINER_YML, HAAR_CASCADE_PATH, BASE_DIR

logger = logging.getLogger(__name__)

class FaceRecognitionService:
    """Handles face detection, training, and recognition operations."""

    def __init__(self):
        self.detector = self._get_haar_detector()
        self.recognizer = None
        self.trained_students: Dict[int, str] = {}

    def _get_haar_detector(self) -> cv2.CascadeClassifier:
        """Get Haar cascade classifier with proper error handling."""
        cascade_path = HAAR_CASCADE_PATH

        if not os.path.exists(cascade_path):
            # Try system default path
            default_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(default_path):
                cascade_path = default_path
                print(f"Using system Haar cascade: {cascade_path}")
            else:
                raise RuntimeError(f"Haar cascade not found at {HAAR_CASCADE_PATH} or {default_path}")

        detector = cv2.CascadeClassifier(cascade_path)
        if detector.empty():
            raise RuntimeError("Failed to load Haar cascade classifier.")
        return detector

    def _ensure_opencv_face_available(self):
        """Ensure OpenCV contrib is available for LBPH."""
        if not hasattr(cv2, 'face') or not hasattr(cv2.face, 'LBPHFaceRecognizer_create'):
            raise RuntimeError(
                "LBPH recognizer not found. Install OpenCV-contrib-python: pip install opencv-contrib-python"
            )

    def _resize_face_roi(self, face_roi: np.ndarray, target_size: Tuple[int, int] = (150, 150)) -> np.ndarray:
        """Resize face ROI to standard size for consistent recognition."""
        return cv2.resize(face_roi, target_size, interpolation=cv2.INTER_LANCZOS4)

    def get_images_and_labels(self, path: str) -> Tuple[List[np.ndarray], List[int]]:
        """
        Process images and extract faces and enrollment IDs.

        Optimized version with better error handling and performance.
        """
        image_paths = [
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        face_samples = []
        ids = []
        processed = 0
        errors = 0

        for image_path in image_paths:
            try:
                # Load and convert to grayscale
                pil_image = Image.open(image_path).convert('L')
                image_array = np.array(pil_image, 'uint8')

                if image_array.size == 0:
                    errors += 1
                    continue

                # Extract enrollment ID from filename
                filename = os.path.split(image_path)[-1]
                parts = filename.split('.')
                if len(parts) < 3:
                    errors += 1
                    continue

                enrollment_str = parts[1]
                try:
                    enrollment_id = int(enrollment_str)
                except ValueError:
                    # Fallback to hash for non-numeric enrollments
                    enrollment_id = abs(hash(enrollment_str)) % (10 ** 8)

                # Detect faces with optimized parameters
                faces = self.detector.detectMultiScale(
                    image_array,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30),
                    maxSize=(300, 300)
                )

                if not len(faces):
                    errors += 1
                    continue

                # Process each face found
                for (x, y, w, h) in faces:
                    if w < 30 or h < 30:
                        continue

                    face_roi = image_array[y:y + h, x:x + w]
                    face_resized = self._resize_face_roi(face_roi)

                    face_samples.append(face_resized)
                    ids.append(enrollment_id)
                    processed += 1

                    # Store student info mapping
                    self.trained_students[enrollment_id] = parts[0]  # student name

            except Exception as e:
                logger.warning(f"Error processing {image_path}: {e}")
                errors += 1

        logger.info(f"Training data processed: {processed} faces, {errors} errors")
        return face_samples, ids

    def train_model(self, save_path: str = TRAINER_YML) -> str:
        """
        Train the face recognition model.

        Args:
            save_path: Path to save the trained model

        Returns:
            Path to saved model
        """
        self._ensure_opencv_face_available()

        logger.info("Starting model training...")
        faces, ids = self.get_images_and_labels(TRAINING_IMAGES_DIR)

        if not faces or not ids:
            raise ValueError("No training data found. Please capture training images first.")

        # Initialize and train recognizer
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,
            neighbors=8,
            grid_x=8,
            grid_y=8,
            threshold=100.0
        )

        # Convert to numpy arrays
        faces_array = np.array(faces, dtype=np.uint8)
        ids_array = np.array(ids, dtype=np.int32)

        # Train the model
        self.recognizer.train(faces_array, ids_array)

        # Save the model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.recognizer.save(save_path)

        logger.info(f"Model trained and saved to {save_path} ({len(faces)} samples)")
        return save_path

    def load_model(self, model_path: str = TRAINER_YML) -> bool:
        """
        Load a trained model.

        Args:
            model_path: Path to the trained model

        Returns:
            True if loaded successfully, False otherwise
        """
        if not os.path.exists(model_path):
            logger.warning(f"Model not found at {model_path}")
            return False

        try:
            self._ensure_opencv_face_available()
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(model_path)
            logger.info(f"Model loaded from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def recognize_face(self, face_roi: np.ndarray, confidence_threshold: float = 75.0) -> Tuple[Optional[int], float]:
        """
        Recognize a face from an ROI.

        Args:
            face_roi: Face region of interest
            confidence_threshold: Maximum confidence value (lower is better match)

        Returns:
            Tuple of (enrollment_id, confidence) or (None, -1) if no match
        """
        if self.recognizer is None:
            return None, -1.0

        try:
            # Resize and prepare face for recognition
            face_resized = self._resize_face_roi(face_roi)

            # Predict
            enrollment_id, confidence = self.recognizer.predict(face_resized)

            if confidence > confidence_threshold:
                return None, confidence  # No match

            return enrollment_id, confidence

        except Exception as e:
            logger.error(f"Face recognition error: {e}")
            return None, -1.0

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a frame.

        Args:
            frame: Input image/frame

        Returns:
            List of face rectangles (x, y, w, h)
        """
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            faces = self.detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                maxSize=(300, 300)
            )
            return [(x, y, w, h) for (x, y, w, h) in faces]
        except Exception as e:
            logger.error(f"Face detection error: {e}")
            return []

    def get_student_name(self, enrollment_id: int, fallback_lookup: Optional[Dict[str, str]] = None) -> str:
        """
        Get student name from enrollment ID.

        Args:
            enrollment_id: Student enrollment number
            fallback_lookup: Optional dictionary for name lookup

        Returns:
            Student name or "Unknown"
        """
        # Try internal mapping first
        name = self.trained_students.get(enrollment_id, "")

        # Try fallback lookup if provided
        if not name and fallback_lookup:
            name = fallback_lookup.get(str(enrollment_id), "")

        return name or "Unknown"

# Global face recognition service instance (lazy loaded)
_face_service_instance = None

def get_face_service() -> FaceRecognitionService:
    """Get the global face recognition service instance (lazy loaded)."""
    global _face_service_instance
    if _face_service_instance is None:
        try:
            _face_service_instance = FaceRecognitionService()
        except Exception as e:
            print(f"Warning: Could not initialize face service: {e}")
            # Return a mock service that won't crash
            class MockFaceService:
                def detect_faces(self, frame): return []
                def recognize_face(self, roi, threshold=75): return None, -1.0
                def load_model(self, path=None): return False
                def train_model(self, path=None): return None
            _face_service_instance = MockFaceService()
    return _face_service_instance

# For backward compatibility, provide a stub instance
face_service = None
