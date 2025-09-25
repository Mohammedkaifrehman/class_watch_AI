#!/usr/bin/env python3
"""
Enhanced Training Image Capture Script
Captures multiple images for better face recognition accuracy
"""

import cv2
import os
import time
import tkinter as tk
from tkinter import simpledialog, messagebox
import threading
from config import BASE_DIR, get_db_connection

# Configuration
TRAINING_IMAGES_DIR = os.path.join(BASE_DIR, 'TrainingImages')
HAAR_PATH = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')

def get_student_info():
    """Get student information from user"""
    root = tk.Tk()
    root.withdraw()  # Hide the main window

    # Get enrollment number
    enrollment = simpledialog.askstring("Student Enrollment",
                                      "Enter student enrollment number:",
                                      parent=root)
    if not enrollment:
        return None, None

    # Get student name
    name = simpledialog.askstring("Student Name",
                                "Enter student name:",
                                parent=root)
    if not name:
        return None, None

    # Validate against database
    connection, error = get_db_connection()
    if connection is None:
        messagebox.showerror("Database Error", f"Cannot connect to database: {error}")
        return None, None

    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT name FROM student_info WHERE enrollment = %s", (enrollment.strip(),))
            result = cursor.fetchone()

            if result is None:
                messagebox.showerror("Student Not Found",
                                   f"No student found with enrollment '{enrollment}'")
                return None, None

            db_name = result['name'].strip()
            if db_name.lower() != name.strip().lower():
                messagebox.showerror("Name Mismatch",
                                   f"Name mismatch!\nDatabase: '{db_name}'\nYour input: '{name}'")
                return None, None

            return enrollment.strip(), db_name

    except Exception as e:
        messagebox.showerror("Database Error", f"Error validating student: {e}")
        return None, None
    finally:
        connection.close()

def capture_images(enrollment, name, target_count=100):
    """Capture training images for a student"""

    # Check if images already exist
    existing_images = []
    if os.path.exists(TRAINING_IMAGES_DIR):
        existing_images = [f for f in os.listdir(TRAINING_IMAGES_DIR)
                          if f.startswith(f"{name}.{enrollment}.") and f.endswith('.jpg')]

    if existing_images:
        response = messagebox.askyesno("Images Exist",
                                     f"Found {len(existing_images)} existing images for {name}.\n"
                                     "Do you want to add more images?")
        if not response:
            print(f"Operation cancelled. {len(existing_images)} images already exist.")
            return len(existing_images)

    print(f"🎯 Starting image capture for: {name} (Enrollment: {enrollment})")
    print(f"📷 Target: {target_count} images")
    print("💡 Tips: Ensure good lighting, different angles, and clean background")
    print("Press 'q' to stop capture early")

    try:
        # Initialize camera
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            print("❌ Error: Could not access camera")
            return 0

        # Initialize face detector
        detector = cv2.CascadeClassifier(HAAR_PATH)
        if detector.empty():
            print("❌ Error: Could not load face detection model")
            return 0

        sample_num = len(existing_images)
        captured_count = 0

        print("\n📸 Starting image capture...")
        print("Position yourself in front of the camera")

        while captured_count < target_count:
            ret, img = cam.read()
            if not ret:
                print("❌ Error: Could not read camera frame")
                break

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.3, 5)

            # Draw rectangles around detected faces
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

                # Auto-capture when face is detected
                if len(faces) > 0:
                    sample_num += 1
                    filename = os.path.join(TRAINING_IMAGES_DIR,
                                          f"{name}.{enrollment}.{sample_num}.jpg")

                    # Save the face region
                    face_img = gray[y:y+h, x:x+w]
                    cv2.imwrite(filename, face_img)

                    captured_count += 1

                    # Visual feedback
                    cv2.putText(img, f"Captured: {captured_count}/{target_count}",
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    print(f"📸 Captured image {sample_num} ({captured_count}/{target_count})")

                    # Small delay between captures
                    time.sleep(0.5)

            # Show live preview
            cv2.putText(img, f"Target: {target_count} images | Press 'q' to stop",
                       (10, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Training Image Capture', img)

            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n🛑 Capture stopped by user")
                break

        # Cleanup
        cam.release()
        cv2.destroyAllWindows()

        total_images = sample_num
        print("\n✅ Image capture completed!")
        print(f"📊 Total images for {name}: {total_images}")
        print(f"📁 Location: {TRAINING_IMAGES_DIR}")

        if total_images >= 70:
            print("🎉 Excellent! You have enough images for good accuracy.")
        elif total_images >= 50:
            print("👍 Good! You have decent training data.")
        elif total_images >= 30:
            print("⚠️  Moderate training data. Consider capturing more images.")
        else:
            print("❌ Insufficient training data. Please capture more images.")

        return total_images

    except Exception as e:
        print(f"❌ Error during image capture: {e}")
        return 0

def show_current_training_data():
    """Show current training data statistics"""
    print("\n📊 CURRENT TRAINING DATA STATISTICS")
    print("=" * 50)

    if not os.path.exists(TRAINING_IMAGES_DIR):
        print("❌ TrainingImages directory not found")
        return

    # Get all training images
    all_images = [f for f in os.listdir(TRAINING_IMAGES_DIR) if f.endswith('.jpg')]

    if not all_images:
        print("❌ No training images found")
        return

    print(f"📸 Total training images: {len(all_images)}")

    # Group by student
    students = {}
    for img in all_images:
        try:
            parts = img.split('.')
            if len(parts) >= 3:
                name = parts[0]
                enrollment = parts[1]
                student_key = f"{name} ({enrollment})"

                if student_key not in students:
                    students[student_key] = 0
                students[student_key] += 1
        except:
            continue

    print(f"👥 Total students: {len(students)}")
    print("\n📋 Images per student:")

    for student, count in sorted(students.items()):
        status = "✅ Excellent" if count >= 70 else "👍 Good" if count >= 50 else "⚠️  Moderate" if count >= 30 else "❌ Poor"
        print(f"   {student}: {count} images - {status}")

    # Overall assessment
    avg_images = sum(students.values()) / len(students)
    print(f"\n📈 Average images per student: {avg_images:.1f}")

    if avg_images >= 70:
        print("🎉 Overall: Excellent training data!")
    elif avg_images >= 50:
        print("👍 Overall: Good training data")
    elif avg_images >= 30:
        print("⚠️  Overall: Moderate training data - consider adding more images")
    else:
        print("❌ Overall: Poor training data - need more images for good accuracy")

def main():
    """Main function"""
    print("🎯 ENHANCED TRAINING IMAGE CAPTURE")
    print("=" * 50)
    print("This script will help you capture more training images")
    print("to improve your face recognition accuracy.")

    # Show current training data
    show_current_training_data()

    # Get student information
    enrollment, name = get_student_info()
    if not enrollment or not name:
        print("❌ Operation cancelled")
        return

    # Capture images
    captured_count = capture_images(enrollment, name, target_count=120)

    if captured_count > 0:
        print("\n🎉 SUCCESS!")
        print(f"📸 Captured {captured_count} new images for {name}")
        print("\n🔄 Next steps:")
        print("1. Run the training script to retrain the model")
        print("2. Test the improved accuracy")
        print("3. Repeat for other students if needed")

        # Ask if user wants to train the model now
        root = tk.Tk()
        root.withdraw()
        if messagebox.askyesno("Train Model", "Do you want to train the model now with the new images?"):
            print("\n🤖 Training model...")
            try:
                import training
                training.trainimg()
                print("✅ Model training completed!")
            except Exception as e:
                print(f"❌ Training failed: {e}")
                print("You can train manually by running: python training.py")
    else:
        print("❌ No images were captured")

if __name__ == "__main__":
    main()
