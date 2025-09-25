import cv2
import numpy as np
import pandas as pd
import os
import sys
import logging
from pathlib import Path
import time

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceRecognitionTester:
    """Class for testing face recognition models with comprehensive accuracy metrics"""

    def __init__(self, model_path="TrainingImageLabel/trainer.yml", student_details_path="StudentDetails/StudentDetails.csv"):
        self.model_path = Path(model_path)
        self.student_details_path = Path(student_details_path)
        self.recognizer = None
        self.face_cascade = None
        self.student_details = {}

        # Test metrics
        self.test_results = {
            'total_faces': 0,
            'recognized_faces': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'accuracy_score': 0.0,
            'recognition_times': [],
            'confidence_scores': [],
            'detailed_results': []
        }

        # Initialize components
        self._load_model()
        self._load_face_detector()
        self._load_student_details()

    def _load_model(self):
        """Load the trained face recognition model"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Elite model file not found: {self.model_path}")

        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(str(self.model_path))
            logger.info(f"🏆 Elite model loaded successfully from {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load elite model: {str(e)}")

    def _load_face_detector(self):
        """Load the advanced face detection cascade"""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        if self.face_cascade.empty():
            raise RuntimeError("Failed to load advanced face detection cascade")

        logger.info("🎯 Advanced face detector loaded successfully")

    def _load_student_details(self):
        """Load comprehensive student details from CSV"""
        if self.student_details_path.exists():
            try:
                df = pd.read_csv(self.student_details_path)
                self.student_details = dict(zip(df['Enrollment'].astype(str), df['Name']))
                logger.info(f"📚 Loaded details for {len(self.student_details)} elite students")
            except Exception as e:
                logger.warning(f"⚠️ Failed to load student details: {str(e)}")
                self.student_details = {}
        else:
            logger.warning(f"⚠️ Student details file not found: {self.student_details_path}")
            self.student_details = {}

    def recognize_face_ultra(self, face_roi, confidence_threshold=70):
        """Ultra-accurate face recognition with advanced confidence metrics"""
        if self.recognizer is None:
            raise RuntimeError("Elite model not loaded")

        # Ultra-enhanced preprocessing
        face_roi = cv2.resize(face_roi, (200, 200), interpolation=cv2.INTER_LANCZOS4)
        face_roi = cv2.equalizeHist(face_roi)
        face_roi = cv2.GaussianBlur(face_roi, (3, 3), 0)

        # CLAHE for ultimate contrast
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
        face_roi = clahe.apply(face_roi)

        # Final normalization
        face_roi = cv2.normalize(face_roi, None, 0, 255, cv2.NORM_MINMAX)

        # Recognize with timing
        start_time = time.time()
        student_id, confidence = self.recognizer.predict(face_roi)
        recognition_time = time.time() - start_time

        return student_id, confidence, recognition_time

    def test_accuracy_comprehensive(self, test_images_path="test_images/", confidence_threshold=80):
        """Perform comprehensive accuracy testing"""
        test_images_path = Path(test_images_path)

        if not test_images_path.exists():
            logger.warning(f"Test images directory not found: {test_images_path}")
            logger.info("Creating test directory - please add test images...")
            test_images_path.mkdir(exist_ok=True)
            return self.test_results

        test_files = list(test_images_path.glob("*.jpg")) + list(test_images_path.glob("*.jpeg")) + list(test_images_path.glob("*.png"))

        if not test_files:
            logger.warning("No test images found for accuracy testing")
            return self.test_results

        logger.info(f"🎯 Starting COMPREHENSIVE ACCURACY TEST on {len(test_files)} images...")

        # Reset test results
        self.test_results = {
            'total_faces': 0,
            'recognized_faces': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'accuracy_score': 0.0,
            'recognition_times': [],
            'confidence_scores': [],
            'detailed_results': []
        }

        for image_path in test_files:
            try:
                # Load test image
                image = cv2.imread(str(image_path))
                if image is None:
                    logger.error(f"Could not load test image: {image_path}")
                    continue

                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                # Ultra-advanced face detection for testing
                faces = []
                detection_configs = [
                    {"scaleFactor": 1.03, "minNeighbors": 5, "flags": cv2.CASCADE_SCALE_IMAGE},
                    {"scaleFactor": 1.05, "minNeighbors": 4, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_FIND_BIGGEST_OBJECT},
                    {"scaleFactor": 1.08, "minNeighbors": 3, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_ROUGH_SEARCH},
                    {"scaleFactor": 1.12, "minNeighbors": 2, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_CANNY_PRUNING},
                ]

                for config in detection_configs:
                    detected_faces = self.face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=config["scaleFactor"],
                        minNeighbors=config["minNeighbors"],
                        minSize=(60, 60),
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
                                if overlap_ratio > 0.15:
                                    overlaps = True
                                    break
                        if not overlaps and w > 70 and h > 70:
                            faces.append((x, y, w, h))
                    if len(faces) >= 5:  # Stop if we have enough faces
                        break

                # Process each detected face
                for i, (x, y, w, h) in enumerate(faces):
                    face_roi = gray[y:y+h, x:x+w]

                    # Get expected student ID from filename (format: name.enrollment.jpg)
                    filename = image_path.stem
                    parts = filename.split('.')
                    expected_id = parts[1] if len(parts) >= 3 else "unknown"
                    expected_name = self.student_details.get(expected_id, "Unknown")

                    # Ultra-accurate recognition
                    student_id, confidence, recognition_time = self.recognize_face_ultra(face_roi, confidence_threshold)

                    self.test_results['total_faces'] += 1
                    self.test_results['recognition_times'].append(recognition_time)
                    self.test_results['confidence_scores'].append(confidence)

                    predicted_name = self.student_details.get(str(student_id), f"ID_{student_id}")
                    recognized = confidence < confidence_threshold and str(student_id) in self.student_details

                    # Accurate assessment
                    if expected_id == "unknown":
                        # Unknown face test
                        if not recognized:
                            result = "✅ PASS (correctly rejected unknown face)"
                        else:
                            result = "❌ FAIL (incorrectly recognized unknown face)"
                            self.test_results['false_positives'] += 1
                    else:
                        # Known face test
                        if recognized and str(student_id) == expected_id:
                            result = "✅ PASS (correctly recognized)"
                            self.test_results['recognized_faces'] += 1
                        elif recognized and str(student_id) != expected_id:
                            result = "❌ FAIL (wrong person recognized)"
                            self.test_results['false_positives'] += 1
                        else:
                            result = "❌ FAIL (failed to recognize known face)"
                            self.test_results['false_negatives'] += 1

                    # Store detailed results
                    self.test_results['detailed_results'].append({
                        'image': image_path.name,
                        'face_index': i + 1,
                        'expected_id': expected_id,
                        'expected_name': expected_name,
                        'predicted_id': str(student_id),
                        'predicted_name': predicted_name,
                        'confidence': confidence,
                        'recognition_time': recognition_time,
                        'result': result
                    })

                    print(f"📊 Test result for {image_path.name} (face {i+1}): {result}")

            except Exception as e:
                logger.error(f"Error testing {image_path.name}: {str(e)}")

        # Calculate final metrics
        self._calculate_accuracy_metrics()

        return self.test_results

    def _calculate_accuracy_metrics(self):
        """Calculate comprehensive accuracy metrics"""
        total_faces = self.test_results['total_faces']
        if total_faces == 0:
            logger.warning("No faces processed - cannot calculate accuracy")
            return

        recognized_faces = self.test_results['recognized_faces']
        false_positives = self.test_results['false_positives']
        false_negatives = self.test_results['false_negatives']

        # Accuracy calculation (weighted by different error types)
        accuracy = (recognized_faces - (false_positives * 0.5) - (false_negatives * 0.3)) / total_faces
        accuracy = max(0, min(1, accuracy))  # Clamp to [0, 1]

        self.test_results['accuracy_score'] = accuracy

    def test_realtime_ultra(self, confidence_threshold=80, max_duration=None):
        """Ultra-accurate real-time testing with comprehensive metrics"""
        logger.info("🎬 Starting ULTRA-ACCURATE Real-time Face Recognition Test")
        logger.info("🕹️ Controls: 'q' to quit | 's' for status | 'r' to reset | 'p' for performance report")

        # Initialize elite camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not access elite webcam")

        # Ultra-premium camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)

        # Test tracking
        recognition_history = {}
        frame_count = 0
        start_time = time.time()
        real_time_results = []

        # Performance tracking
        processing_times = []
        fps_history = []

        try:
            while True:
                current_time = time.time()
                frame_count += 1

                frame_start = time.time()
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from elite camera")
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Elite multi-scale face detection
                faces = []
                detection_configs = [
                    {"scaleFactor": 1.03, "minNeighbors": 5, "flags": cv2.CASCADE_SCALE_IMAGE},
                    {"scaleFactor": 1.05, "minNeighbors": 4, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_FIND_BIGGEST_OBJECT},
                    {"scaleFactor": 1.08, "minNeighbors": 3, "flags": cv2.CASCADE_SCALE_IMAGE | cv2.CASCADE_DO_ROUGH_SEARCH},
                ]

                for config in detection_configs:
                    detected_faces = self.face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=config["scaleFactor"],
                        minNeighbors=config["minNeighbors"],
                        minSize=(80, 80),
                        maxSize=(400, 400),
                        flags=config["flags"]
                    )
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
                        if not overlaps:
                            faces.append((x, y, w, h))
                    if len(faces) >= 3:
                        break

                # Process detected faces
                for (x, y, w, h) in faces:
                    face_roi = gray[y:y+h, x:x+w]

                    try:
                        # Ultra-accurate recognition
                        student_id, confidence, recognition_time = self.recognize_face_ultra(face_roi, confidence_threshold)
                        processing_times.append(time.time() - frame_start)

                        if confidence < confidence_threshold and str(student_id) in self.student_details:
                            # Success
                            student_name = self.student_details[str(student_id)]

                            if str(student_id) not in recognition_history:
                                recognition_history[str(student_id)] = {
                                    'name': student_name,
                                    'first_seen': current_time,
                                    'last_seen': current_time,
                                    'count': 0,
                                    'avg_confidence': 0,
                                    'avg_time': 0
                                }

                            hist = recognition_history[str(student_id)]
                            hist['count'] += 1
                            hist['last_seen'] = current_time
                            hist['avg_confidence'] = ((hist['avg_confidence'] * (hist['count'] - 1)) + confidence) / hist['count']
                            hist['avg_time'] = ((hist['avg_time'] * (hist['count'] - 1)) + recognition_time) / hist['count']

                            # Elite visual feedback
                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                            cv2.putText(frame, f"🏆 {student_name}", (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                            cv2.putText(frame, f"Confidence: {confidence:.1f}%", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            cv2.putText(frame, f"⚡ {recognition_time:.3f}s", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        else:
                            # Unknown face
                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                            cv2.putText(frame, "❓ Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                    except Exception as e:
                        logger.error(f"Recognition error: {str(e)}")
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                        cv2.putText(frame, "⚠️ Error", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Ultra-enhanced status display
                elapsed_time = current_time - start_time
                fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                fps_history.append(fps)

                avg_fps = np.mean(fps_history[-10:]) if fps_history else 0
                avg_processing = np.mean(processing_times[-10:]) if processing_times else 0

                status_text = f"Elite Mode: {len(recognition_history)} recognized | FPS: {avg_fps:.1f} | Processing: {avg_processing:.3f}s"
                cv2.putText(frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                if max_duration and (current_time - start_time) >= max_duration:
                    break

                remaining = max_duration - (current_time - start_time) if max_duration else 0
                if max_duration and remaining > 0:
                    time_text = f"Test ends: {remaining:.0f}s remaining"
                    cv2.putText(frame, time_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # Controls
                cv2.putText(frame, "Q: Quit | S: Status | R: Reset | P: Performance", (10, frame.shape[0] - 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                cv2.imshow('ULTRA-ACCURATE Face Recognition Test - Elite Performance Mode', frame)

                # Handle controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    print(f"\n📊 STATUS REPORT:")
                    print(f"   👥 Students recognized: {len(recognition_history)}")
                    print(f"   ⏱️ Elapsed time: {elapsed_time:.1f} seconds")
                    print(f"   📹 Average FPS: {avg_fps:.1f}")
                    print(f"   ⚡ Average processing time: {avg_processing:.3f} seconds")
                    for sid, data in recognition_history.items():
                        print(f"   🎯 {data['name']} (ID:{sid}): {data['count']} detections, avg conf: {data['avg_confidence']:.1f}%")
                elif key == ord('r'):
                    recognition_history.clear()
                    processing_times.clear()
                    logger.info("Test data reset")
                elif key == ord('p'):
                    self._show_performance_report(fps_history, processing_times, recognition_history)

        finally:
            cap.release()
            cv2.destroyAllWindows()

        # Final comprehensive report
        self._generate_ultra_test_report(recognition_history, frame_count, elapsed_time, processing_times, fps_history)

    def _show_performance_report(self, fps_history, processing_times, recognition_history):
        """Show detailed performance metrics"""
        print(f"\n🚀 ELITE PERFORMANCE REPORT:")
        print("=" * 60)
        print(f"🎬 Frames processed: {len(fps_history)}")
        print(f"📊 Average FPS: {np.mean(fps_history):.1f}")
        print(f"⚡ Fastest FPS: {np.max(fps_history):.1f}")
        print(f"🐌 Slowest FPS: {np.min(fps_history):.1f}")
        print(f"🕒 Average processing time: {np.mean(processing_times):.3f}s")
        print(f"⚡ Fastest recognition: {np.min(processing_times):.3f}s")
        print(f"🐌 Slowest recognition: {np.max(processing_times):.3f}s")
        print("=" * 60)

    def _generate_ultra_test_report(self, recognition_history, frame_count, duration, processing_times, fps_history):
        """Generate comprehensive ultra test report"""
        print(f"\n🏆 ULTRA-ACCURATE TEST COMPLETED!")
        print("=" * 70)
        print(f"⏱️ Test Duration: {duration:.1f} seconds")
        print(f"📹 Total Frames: {frame_count}")
        print(f"🎬 Average FPS: {np.mean(fps_history):.1f}")
        print(f"👥 Unique Students Recognized: {len(recognition_history)}")
        print(f"⚡ Average Processing Time: {np.mean(processing_times):.3f}s")
        print(f"🧮 Recognition Rate: {len(recognition_history) / max(len(self.student_details), 1) * 100:.1f}% of enrolled students")

        if recognition_history:
            print(f"\n🎯 RECOGNITION DETAILS:")
            sorted_students = sorted(recognition_history.items(), key=lambda x: x[1]['count'], reverse=True)
            for sid, data in sorted_students[:5]:  # Top 5
                print(f"   🏆 {data['name']} (ID:{sid}): {data['count']} detections")
                print(f"      📊 Avg confidence: {data['avg_confidence']:.1f}%, Avg time: {data['avg_time']:.3f}s")

        print("=" * 70)
        print("🎉 Ultra-accurate testing completed successfully!")

    def generate_accuracy_report(self):
        """Generate comprehensive accuracy report"""
        if not self.test_results['detailed_results']:
            print("No test results available. Run accuracy test first.")
            return

        print(f"\n🎯 COMPREHENSIVE ACCURACY REPORT:")
        print("=" * 60)
        print(f"📊 Faces Tested: {self.test_results['total_faces']}")
        print(f"✅ Correctly Recognized: {self.test_results['recognized_faces']}")
        print(f"❌ False Positives: {self.test_results['false_positives']}")
        print(f"❌ False Negatives: {self.test_results['false_negatives']}")
        print(f"🎯 Accuracy Score: {self.test_results['accuracy_score']:.3f}")
        print(f"⚡ Average Recognition Time: {np.mean(self.test_results['recognition_times']):.3f}s")
        print(f"📈 Average Confidence: {np.mean(self.test_results['confidence_scores']):.1f}%")

        # Quality rating
        accuracy = self.test_results['accuracy_score']
        if accuracy >= 0.95:
            rating = "🏆 EXCELLENT"
        elif accuracy >= 0.90:
            rating = "✨ VERY GOOD"
        elif accuracy >= 0.85:
            rating = "👍 GOOD"
        elif accuracy >= 0.80:
            rating = "😐 FAIR"
        else:
            rating = "⚠️ NEEDS IMPROVEMENT"

        print(f"🏅 Overall Rating: {rating}")
        print("=" * 60)

def main():
    """Main function for ultra-accurate testing"""
    try:
        print("🎯 ULTRA-ACCURATE FACE RECOGNITION TESTER")
        print("=" * 50)
        print("1. Real-time ultra-accurate testing")
        print("2. Comprehensive accuracy testing")
        print("3. Generate accuracy report")
        print("4. Test model loading")
        print("5. Exit")

        tester = FaceRecognitionTester()

        while True:
            choice = input("\nSelect test mode (1-5): ").strip()

            if choice == '1':
                duration = input("Enter test duration in seconds (or press Enter for unlimited): ").strip()
                max_duration = float(duration) if duration else None

                confidence = input("Enter confidence threshold (default 80): ").strip()
                confidence_threshold = float(confidence) if confidence else 80

                tester.test_realtime_ultra(confidence_threshold, max_duration)

            elif choice == '2':
                test_path = input("Enter test images directory (default 'test_images'): ").strip()
                test_path = test_path if test_path else "test_images"

                confidence = input("Enter confidence threshold (default 80): ").strip()
                confidence_threshold = float(confidence) if confidence else 80

                results = tester.test_accuracy_comprehensive(test_path, confidence_threshold)
                print(f"Accuracy testing completed. Results: {results['accuracy_score']:.3f}")

            elif choice == '3':
                tester.generate_accuracy_report()

            elif choice == '4':
                # Test already done in initialization
                print("✅ Elite model loaded successfully!")

            elif choice == '5':
                print("👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please enter 1, 2, 3, 4, or 5.")

    except KeyboardInterrupt:
        print("\n👋 Testing interrupted by user")
    except Exception as e:
        print(f"❌ Ultra-testing failed: {str(e)}")
        sys.exit(1)

def quick_test(model_path="TrainingImageLabel/trainer.yml"):
    """Quick test of elite model loading"""
    try:
        tester = FaceRecognitionTester(model_path)
        print("✅ ELITE MODEL VALIDATION SUCCESSFUL!")
        print("🤖 Your attendance system is ready for ultra-accurate recognition!")
        return True
    except Exception as e:
        print(f"❌ Elite model validation failed: {str(e)}")
        return False

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        quick_test()
    else:
        main()
