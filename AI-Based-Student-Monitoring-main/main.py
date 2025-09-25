import cv2
import csv
import os
import numpy as np
from PIL import Image
import pandas as pd
import datetime
import time
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from dotenv import load_dotenv

# Import for registered students
try:
    from config import get_connection, STUDENT_CSV_HEADERS
except ImportError:
    get_connection = None
    STUDENT_CSV_HEADERS = ['Name', 'Enrollment', 'Email ID', "Parent's Email", 'Contact Number']

# Load environment variables
load_dotenv()

# Import shared configuration
from config import (
    BASE_DIR, HAAR_CASCADE_PATH, STUDENT_DETAILS_DIR, STUDENT_DETAILS_CSV,
    TRAINING_IMAGES_DIR, TRAINING_LABEL_DIR, TRAINNER_YML, ATTENDANCE_ROOT,
    STUDENT_CSV_HEADERS, ATTENDANCE_CSV_HEADERS,
    get_db_connection, validate_student, sync_csv_to_db, sync_db_to_csv
)
TRAINNER_YML = os.path.join(BASE_DIR, 'TrainingImageLabel', 'trainer.yml')

# For backward compatibility
HAAR_PATH = HAAR_CASCADE_PATH

def save_attendance(subject, attendance_data, date_str=None, time_str=None):
    """
    Save attendance data to a CSV file for the given subject.

    Args:
        subject (str): Subject name, e.g., 'spcc', 'css', 'ai', 'mc'
        attendance_data (list of lists): Each inner list contains [enrollment, name, date, time]
        date_str (str): Date string for filename, e.g., '2023-03-26'
        time_str (str): Time string for filename, e.g., '11-48-38'

    Returns:
        str: The path to the saved CSV file
    """
    if not subject or not attendance_data:
        print("Error: Subject or attendance data is empty.")
        return None

    subject = subject.strip().lower()
    subject_dir = os.path.join(BASE_DIR, 'Attendance_management', 'Attendance', subject)
    os.makedirs(subject_dir, exist_ok=True)

    # Create filename with timestamp if provided
    if date_str and time_str:
        time_formatted = time_str.replace(':', '-')
        file_path = os.path.join(subject_dir, f"{subject}{date_str}{time_formatted}.csv")
    else:
        file_path = os.path.join(subject_dir, f"{subject}.csv")

    try:
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Enrollment', 'Name', 'Date', 'Time'])
            for row in attendance_data:
                if len(row) == 4:
                    writer.writerow(row)
                else:
                    print(f"Warning: Skipping invalid row: {row}")
        print(f"Attendance saved successfully to {file_path}")
        return file_path
    except Exception as e:
        print(f"Error saving attendance: {str(e)}")
        return None

def ensure_initial_files():
    # Ensure critical directories exist
    for directory in [STUDENT_DETAILS_DIR, TRAINING_IMAGES_DIR, TRAINING_LABEL_DIR, ATTENDANCE_ROOT]:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    # Ensure StudentDetails.csv exists with headers matching app.py
    if not os.path.exists(STUDENT_DETAILS_CSV):
        with open(STUDENT_DETAILS_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Name', 'Enrollment', 'Email ID', "Parent's Email", 'Contact Number'])

ensure_initial_files()





# GUI for manually fill attendance

def fill_manually():
    manual_dir = os.path.join(ATTENDANCE_ROOT, 'Manually Attendance')
    if not os.path.exists(manual_dir):
        os.makedirs(manual_dir, exist_ok=True)
    manual_file = os.path.join(manual_dir, 'Manually_fill_attendance.xlsx')
    if not os.path.exists(manual_file):
        try:
            df = pd.DataFrame(columns=['Enrollment', 'Name', 'Date', 'Time', 'Subject', 'Status'])
            df.to_excel(manual_file, index=False)
        except Exception:
            pass
    try:
        os.startfile(manual_file)
    except Exception:
        import subprocess
        subprocess.Popen(f'start "" "{manual_file}"', shell=True)

# For take static for datasets

def take_img(enrollment, name):
    Enrollment = enrollment
    Name = name
    # Validate against app.py database
    connection, error = get_db_connection()
    if connection is None:
        print(f"Database connection error: {error}")
    try:
        with connection.cursor() as cursor:
            # Check if enrollment exists
            cursor.execute("SELECT name FROM student_info WHERE enrollment = %s", (Enrollment.strip(),))
            result = cursor.fetchone()
            if result is None:
                # Enrollment not found
                print("No name and enrollment found.")
                return
            db_name = result['name'].strip().lower()
            input_name = Name.strip().lower()
            if db_name != input_name:
                # Name mismatch
                print("Mismatch name and enrollment.")
                return
            # Valid, proceed
    except Exception as e:
        print(f"Database error: {str(e)}")
        return
    finally:
        connection.close()

    try:
        cam = cv2.VideoCapture(0)
        detector = cv2.CascadeClassifier(HAAR_PATH)
        sampleNum = 0
        while True:
            ret, img = cam.read()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                sampleNum += 1
                cv2.imwrite(os.path.join(TRAINING_IMAGES_DIR, f"{Name}.{Enrollment}.{sampleNum}.jpg"), gray[y:y+h, x:x+w])
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                print(f"Samples taken: {sampleNum}")
            cv2.imshow('Frame', img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            elif sampleNum >= 200:
                break
        cam.release()
        cv2.destroyAllWindows()
        # Sync the new student to database
        try:
            sync_csv_to_db()
            res = f"Images Saved for Enrollment : {Enrollment} Name : {Name}"
            print(res)
        except Exception as sync_err:
            print(f"Warning: Could not sync to database: {sync_err}")
            res = f"Images Saved for Enrollment : {Enrollment} Name : {Name} (DB sync failed)"
            print(res)
    except Exception as e:
        f = f'Error: {str(e)}'
        print(f)

# For train the model
def trainimg():
    # Use LBPH with optimized parameters for better accuracy
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    global detector
    detector = cv2.CascadeClassifier(HAAR_PATH)

    try:
        global faces, Id
        faces, Id = getImagesAndLabels(TRAINING_IMAGES_DIR)
        if len(faces) == 0:
            print("No training images found. Please take images first.")
            return
    except Exception as e:
        print('Please make "TrainingImages" folder & put Images')
        return

    try:
        # Convert Id list to numpy array
        id_array = np.array(Id, dtype=np.int32)

        # ✅ Debug: show dataset distribution per student
        students, counts = np.unique(id_array, return_counts=True)
        print("\n📊 Training dataset distribution:")
        for sid, count in zip(students, counts):
            print(f"   Enrollment {sid}: {count} images")

        print(f"\nTraining model with {len(faces)} faces from {len(students)} unique students...")

        # Train the recognizer
        recognizer.train(faces, id_array)
        print(f"Model trained successfully with {len(faces)} samples.")
    except Exception as e:
        print(f"Training failed: {str(e)}")
        return

    try:
        recognizer.save(TRAINNER_YML)
        print("Model saved successfully at:", TRAINNER_YML)
    except Exception as e:
        print('Please make "TrainingImageLabel" folder')
        return

    print("✅ Model Training Completed")

def trainimg_specific(specific_name=None, specific_enrollment=None):
    """Train the model using only images for a specific student"""
    print(f"🔍 Starting selective training for: {specific_name or specific_enrollment}")

    # Use LBPH with optimized parameters for better accuracy
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    global detector
    detector = cv2.CascadeClassifier(HAAR_PATH)

    try:
        # Filter images based on student's name or enrollment
        faces, Id = getImagesAndLabels_specific(TRAINING_IMAGES_DIR, specific_name, specific_enrollment)
        if len(faces) == 0:
            print(f"❌ No training images found for student: {specific_name or specific_enrollment}")
            return
    except Exception as e:
        print(f'❌ Error filtering images: {e}')
        return

    try:
        # Convert Id list to numpy array
        id_array = np.array(Id, dtype=np.int32)

        # Debug: show dataset distribution for specific student
        students, counts = np.unique(id_array, return_counts=True)
        print(f"\n📊 Selective Training Results:")
        for sid, count in zip(students, counts):
            print(f"   Enrollment {sid}: {count} images")

        if len(students) > 1:
            print("⚠️ Warning: Multiple students found, only the specified student should be included")
        elif len(students) == 1:
            print(f"✅ Correctly filtered for single student (ID: {students[0]})")
        else:
            print("❌ Error: No students found in filtered data")

        print(f"\n🧠 Training model with {len(faces)} faces for {len(students)} student...")

        # Train the recognizer
        recognizer.train(faces, id_array)
        print(f"✅ Model trained successfully with {len(faces)} samples for selected student.")
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return

    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(TRAINNER_YML), exist_ok=True)
        # Overwrite the trainer file
        recognizer.save(TRAINNER_YML)
        print(f"💾 Model saved successfully at: {TRAINNER_YML}")
        print(f"🎯 Selective Training Complete - Model now only recognizes: {specific_name or specific_enrollment}")
    except Exception as e:
        print(f'❌ Error saving model: {e}')
        return

    print(f"\n🚀 Selective Model Training Completed for {specific_name or specific_enrollment}")
    print("💡 This model will only recognize the selected student during attendance!")

def getImagesAndLabels_specific(path, specific_name=None, specific_enrollment=None):
    """Get images and labels only for a specific student"""
    imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]

    # Filter images based on student's criteria
    filtered_paths = []
    for imagePath in imagePaths:
        filename = os.path.split(imagePath)[-1]
        parts = filename.split(".")

        if len(parts) < 3:
            continue

        name_part = parts[0].lower()
        enrollment_part = parts[1].lower()

        # Check if this image belongs to the requested student
        if specific_name and name_part == specific_name.lower():
            filtered_paths.append(imagePath)
        elif specific_enrollment and enrollment_part == specific_enrollment.lower():
            filtered_paths.append(imagePath)

    # Create empty face list
    faceSamples = []
    Ids = []

    # Process only the filtered images
    for imagePath in filtered_paths:
        try:
            # loading the image and converting it to gray scale
            pilImage = Image.open(imagePath).convert('L')
            # Now we are converting the PIL image into numpy array
            imageNp = np.array(pilImage, 'uint8')
            # Apply histogram equalization to improve contrast
            imageNp = cv2.equalizeHist(imageNp)

            # Extract Enrollment ID (second field in filename)
            parts = os.path.split(imagePath)[-1].split(".")
            Id = int(parts[1])

            # extract the face from the training image sample
            faces = detector.detectMultiScale(imageNp)
            # If a face is there then append that in the list as well as Id of it
            for (x, y, w, h) in faces:
                face_roi = imageNp[y:y + h, x:x + w]
                # Apply additional equalization to face ROI for better quality
                face_roi = cv2.equalizeHist(face_roi)
                faceSamples.append(face_roi)
                Ids.append(Id)

        except Exception as e:
            print(f"⚠️ Error processing {imagePath}: {e}")
            continue

    print(f"✅ Filtered {len(filtered_paths)} images for student: {specific_name or specific_enrollment}")
    return faceSamples, Ids


def getImagesAndLabels(path):
    # Initialize detector locally to avoid global variable issues
    detector = cv2.CascadeClassifier(HAAR_PATH)

    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    # create empty face list
    faceSamples = []
    # create empty ID list
    Ids = []

    # now looping through all the image paths and loading the Ids and the images
    for imagePath in imagePaths:
        try:
            # loading the image and converting it to gray scale
            pilImage = Image.open(imagePath).convert('L')
            # Now we are converting the PIL image into numpy array
            imageNp = np.array(pilImage, 'uint8')
            # Apply histogram equalization to improve contrast
            imageNp = cv2.equalizeHist(imageNp)

            # ✅ Validate filename format: Name.Enrollment.Sample.jpg
            filename = os.path.split(imagePath)[-1]
            parts = filename.split(".")
            if len(parts) < 3:
                print(f"⚠️ Skipping invalid filename: {filename}")
                continue

            # Extract Enrollment ID (second field in filename)
            Id = int(parts[1])

            # extract the face from the training image sample
            faces = detector.detectMultiScale(imageNp)
            # If a face is there then append that in the list as well as Id of it
            for (x, y, w, h) in faces:
                face_roi = imageNp[y:y + h, x:x + w]
                # Apply additional equalization to face ROI for better quality
                face_roi = cv2.equalizeHist(face_roi)
                faceSamples.append(face_roi)
                Ids.append(Id)

        except Exception as e:
            print(f"⚠️ Error processing {imagePath}: {e}")
            continue

    return faceSamples, Ids


def perform_automatic_attendance(subject: str, duration: int = 20):
    """Perform automatic attendance using face recognition for the given subject.

    Uses improved face recognition with confidence threshold for better accuracy.
    """
    if not os.path.exists(TRAINNER_YML):
        print("Error: Trained model not found. Please train the model first.")
        return

    # Import here to avoid circular imports
    try:
        from face_recognition_utils import get_face_service
        face_service = get_face_service()
        if not face_service.load_model():
            print("Error: Could not load face recognition model.")
            return
    except ImportError:
        # Fallback to basic OpenCV if face_recognition_utils not available
        print("Warning: Using basic face recognition (face_recognition_utils not available)")
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINNER_YML)
        faceCascade = cv2.CascadeClassifier(HAAR_PATH)
        use_advanced = False
    else:
        use_advanced = True

    # Get student details for name lookup
    student_lookup = {}
    try:
        conn = get_db_connection()[0]  # Assuming it returns (conn, error)
        if conn:
            cursor = conn.cursor()
            try:
                if hasattr(conn, 'get_server_info'):  # MySQL
                    cursor.execute('SELECT enrollment, name FROM student_info')
                    rows = cursor.fetchall()
                    student_lookup = {str(row['enrollment']): row['name'] for row in rows}
                else:  # SQLite
                    cursor.execute('SELECT enrollment, name FROM student_info')
                    rows = cursor.fetchall()
                    student_lookup = {str(row[0]): row[1] for row in rows}
            finally:
                cursor.close()
                conn.close()
    except Exception as e:
        print(f"Warning: Could not load student lookup: {e}")

    # Open camera
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Could not open camera")
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    col_names = ['Enrollment', 'Name', 'Date', 'Time']
    attendance = pd.DataFrame(columns=col_names)

    start_time = time.time()
    end_time = start_time + duration

    recognized_students = set()  # Track recognized students to avoid duplicates per session

    print(f"Starting automatic attendance for {subject} - {duration} seconds")

    while time.time() < end_time:
        ret, im = cam.read()
        if not ret:
            continue

        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

        # Use advanced face detection if available, fallback to Haar cascade
        if use_advanced:
            faces = face_service.detect_faces(gray)
        else:
            faces = faceCascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            if w < 30 or h < 30:
                continue

            face_roi = gray[y:y + h, x:x + w]

            # Initialize variables for this face
            display_name = "Unknown"
            box_color = (0, 0, 255)  # Red for unknown

            if use_advanced:
                enrollment_id, confidence = face_service.recognize_face(face_roi, confidence_threshold=70.0)
            else:
                enrollment_id, confidence = recognizer.predict(face_roi)

            print(f"[DEBUG] Predicted ID={enrollment_id}, Confidence={confidence:.2f}")

            # Apply stricter threshold and set display name
            if confidence < 100:   # Lower threshold to recognize faces more easily
                name_from_lookup = student_lookup.get(str(enrollment_id), f"Student_{enrollment_id}")
                display_name = name_from_lookup
                box_color = (0, 255, 0)  # Green for recognized

                if enrollment_id != -1 and enrollment_id not in recognized_students:
                    ts = time.time()
                    localtime = time.localtime(ts)
                    date = time.strftime('%Y-%m-%d', localtime)
                    time_stamp = time.strftime('%H:%M:%S', localtime)

                    # Add to attendance record
                    attendance.loc[len(attendance)] = [enrollment_id, name_from_lookup, date, time_stamp]
                    recognized_students.add(enrollment_id)

            # Draw rectangle and name for this specific face
            cv2.rectangle(im, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(im, display_name, (x, y - 10), font, 0.8, box_color, 2)

        # Show the frame
        cv2.imshow('Automatic Attendance', im)

        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    if len(attendance) == 0:
        print("No students recognized during attendance session")
        return

    # Drop duplicates and sort
    attendance.drop_duplicates(['Enrollment'], keep='first', inplace=True)
    attendance.sort_values('Enrollment', inplace=True)

    # Save to subject CSV
    subject_dir = os.path.join(BASE_DIR, "Attendance_management", "Attendance", subject)
    os.makedirs(subject_dir, exist_ok=True)

    file_path = os.path.join(subject_dir, f"{subject}.csv")

    # If CSV exists, read existing data and combine
    if os.path.exists(file_path):
        try:
            existing_df = pd.read_csv(file_path)
            attendance = pd.concat([existing_df, attendance], ignore_index=True)
            attendance.drop_duplicates(subset=['Enrollment', 'Date'], keep='last', inplace=True)
        except Exception as e:
            print(f"Warning: Could not read existing CSV, starting fresh: {e}")

    # Sort by Enrollment
    attendance.sort_values('Enrollment', inplace=True)
    attendance.to_csv(file_path, index=False)

    print(f"Attendance saved: {file_path}")
    print(attendance)

    # Insert to database (same logic as before)...
    ts = time.time()
    localtime = time.localtime(ts)
    date = time.strftime('%Y-%m-%d', localtime)
    time_stamp = time.strftime('%H:%M:%S', localtime)
    hour, minute, second = time_stamp.split(":")

    try:
        conn = get_db_connection()[0]
        if conn:
            cur = conn.cursor()
            db_table_name = f"{subject}_{date.replace('-', '_')}_Time_{hour}_{minute}_{second}"

            if hasattr(conn, 'get_server_info'):  # MySQL
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {db_table_name} (
                        ID INT NOT NULL AUTO_INCREMENT,
                        ENROLLMENT varchar(100) NOT NULL,
                        NAME VARCHAR(50) NOT NULL,
                        DATE VARCHAR(20) NOT NULL,
                        TIME VARCHAR(20) NOT NULL,
                        PRIMARY KEY (ID)
                    );
                """)
                insert_data = f"INSERT INTO {db_table_name} (ENROLLMENT, NAME, DATE, TIME) VALUES (%s, %s, %s, %s)"
                values = [(str(row['Enrollment']), str(row['Name']), str(row['Date']), str(row['Time']))
                         for _, row in attendance.iterrows()]
            else:  # SQLite
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {db_table_name} (
                        ID INTEGER PRIMARY KEY AUTOINCREMENT,
                        ENROLLMENT TEXT NOT NULL,
                        NAME TEXT NOT NULL,
                        DATE TEXT NOT NULL,
                        TIME TEXT NOT NULL
                    );
                """)
                insert_data = f"INSERT INTO {db_table_name} (ENROLLMENT, NAME, DATE, TIME) VALUES (?, ?, ?, ?)"
                values = [(str(row['Enrollment']), str(row['Name']), str(row['Date']), str(row['Time']))
                         for _, row in attendance.iterrows()]

            for val in values:
                try:
                    cur.execute(insert_data, val)
                except Exception as e:
                    print(f"Error inserting attendance record: {e}")

            conn.commit()
            cur.close()
            conn.close()
            print(f"Attendance records inserted into database table: {db_table_name}")
    except Exception as e:
        print(f"Database error: {e}")

        # Attendance saved to CSV even if DB fails

# Backward compatibility alias
automatic_attendance = perform_automatic_attendance


# Tkinter GUI Class with Modern UI
class AttendanceSystem:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Attendance Pro - AI Face Recognition System")
        self.root.geometry("1100x800")
        self.root.configure(bg='#1a1a2e')
        self.root.resizable(True, True)

        # Modern styling variables
        self.bg_color = '#1a1a2e'      # Dark navy
        self.surface_color = '#16213e' # Darker surface
        self.accent_color = '#0f3460'  # Medium blue
        self.primary_color = '#533483' # Purple
        self.success_color = '#06ffa5' # Mint green
        self.warning_color = '#ffde7d' # Yellow
        self.danger_color = '#ff6b6b'  # Red
        self.text_color = '#ffffff'    # White text
        self.text_secondary = '#b0b3b8' # Gray text

        # Set window icon if available
        try:
            self.root.iconphoto(True, tk.PhotoImage(file='static/hero.jpeg'))
        except:
            pass

        # Center window on screen
        self.center_window()

        # Initialize variables
        self.is_running = True
        self.current_thread = None

        # Create menu bar
        self.create_menu_bar()

        self.setup_ui()

        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Bind F11 for fullscreen
        self.root.bind('<F11>', self.toggle_fullscreen)
        self.fullscreen = False

    def center_window(self):
        """Center the window on the screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry('{}x{}+{}+{}'.format(width, height, x, y))

    def create_menu_bar(self):
        """Create menu bar with File, Help options"""
        menubar = tk.Menu(self.root)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Exit", command=self.on_closing, accelerator="Alt+F4")
        menubar.add_cascade(label="File", menu=file_menu)

        # Settings menu
        settings_menu = tk.Menu(menubar, tearoff=0)
        settings_menu.add_command(label="Database Settings", command=self.show_database_settings)
        settings_menu.add_command(label="Camera Settings", command=self.show_camera_settings)
        menubar.add_cascade(label="Settings", menu=settings_menu)

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="Help", command=self.show_help)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menubar)

    def show_database_settings(self):
        """Show database configuration dialog"""
        settings_window = tk.Toplevel(self.root)
        settings_window.title("Database Settings")
        settings_window.geometry("400x300")
        settings_window.configure(bg='#f8f9fa')

        # Database type selection
        db_type_label = ttk.Label(settings_window, text="Database Type:", style='Info.TLabel')
        db_type_label.pack(pady=10)
        db_type = tk.StringVar(value="SQLite")
        ttk.Radiobutton(settings_window, text="SQLite", variable=db_type, value="SQLite").pack()
        ttk.Radiobutton(settings_window, text="MySQL", variable=db_type, value="MySQL").pack()

        # Test connection button
        ttk.Button(settings_window, text="Test Connection", command=self.check_db_connection).pack(pady=20)

    def show_camera_settings(self):
        """Show camera configuration dialog"""
        settings_window = tk.Toplevel(self.root)
        settings_window.title("Camera Settings")
        settings_window.geometry("400x200")
        settings_window.configure(bg='#f8f9fa')

        ttk.Label(settings_window, text="Camera settings will be available in future updates.",
                 style='Info.TLabel').pack(pady=20)

    def show_about(self):
        """Show about dialog"""
        about_text = """AI-Based Student Attendance System

Version: 2.0
Built with: Python, Tkinter, OpenCV, Flask

Features:
- Face recognition attendance
- Real-time camera processing
- Database integration
- Web and desktop interfaces
- Automated attendance marking

© 2025 AI-Based Student Monitoring System"""

        messagebox.showinfo("About", about_text)

    def show_help(self):
        """Show help dialog"""
        help_text = """Quick Start Guide:

1. Add Students: Capture face images for new students
2. Train Model: Train the face recognition system
3. Start Attendance: Begin automatic face recognition
4. View Results: Check attendance data and reports

Keyboard Shortcuts:
- Alt+F4: Exit application
- F1: Show help

For detailed documentation, visit the project's README file."""

        messagebox.showinfo("Help", help_text)

    def setup_ui(self):
        # Simple title
        title_label = tk.Label(self.root, text="Face Recognition Attendance System",
                              font=("Arial", 16, "bold"), bg='#1a1a2e', fg='white', pady=10)
        title_label.pack(fill='x')

        # Main frame with simple layout
        main_frame = tk.Frame(self.root, bg='white', padx=20, pady=20)
        main_frame.pack(expand=True, fill='both')

        # Status label
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Click a button to start")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                             bg='#f0f0f0', pady=5)
        status_bar.pack(fill='x', side='bottom')

        # Create input fields and buttons
        input_frame = tk.Frame(main_frame, bg='white')
        input_frame.pack(pady=20)

        # Enrollment input
        tk.Label(input_frame, text="Enrollment:", font=("Arial", 10), bg='white').grid(row=0, column=0, padx=5, pady=5, sticky='e')
        self.enrollment_var = tk.StringVar()
        enrollment_entry = tk.Entry(input_frame, textvariable=self.enrollment_var, font=("Arial", 10), width=20)
        enrollment_entry.grid(row=0, column=1, padx=5, pady=5)

        # Name input
        tk.Label(input_frame, text="Name:", font=("Arial", 10), bg='white').grid(row=0, column=2, padx=5, pady=5, sticky='e')
        self.name_var = tk.StringVar()
        name_entry = tk.Entry(input_frame, textvariable=self.name_var, font=("Arial", 10), width=20)
        name_entry.grid(row=0, column=3, padx=5, pady=5)

        # Clear button
        clear_btn = tk.Button(input_frame, text="Clear", command=self.clear_inputs, font=("Arial", 9))
        clear_btn.grid(row=0, column=4, padx=10, pady=5)

        # Buttons frame for top buttons
        top_buttons_frame = tk.Frame(main_frame, bg='white')
        top_buttons_frame.pack(pady=10)

        # Button 1 - Take Images
        take_img_btn = tk.Button(top_buttons_frame, text="📷 Take Student Images",
                                command=self.take_images_gui,
                                font=("Arial", 12), bg='#4CAF50', fg='white',
                                width=25, height=2, relief='raised')
        take_img_btn.grid(row=0, column=0, padx=10, pady=10)

        # Label for button 1
        take_img_label = tk.Label(top_buttons_frame, text="Capture face images for new students",
                                 bg='white', fg='#666', font=("Arial", 9))
        take_img_label.grid(row=1, column=0, pady=(0,10))

        # Button 2 - Train Model
        train_btn = tk.Button(top_buttons_frame, text="🧠 Train Model",
                             command=self.train_model_gui,
                             font=("Arial", 12), bg='#2196F3', fg='white',
                             width=25, height=2, relief='raised')
        train_btn.grid(row=0, column=1, padx=10, pady=10)

        # Label for button 2
        train_label = tk.Label(top_buttons_frame, text="Train face recognition model",
                              bg='white', fg='#666', font=("Arial", 9))
        train_label.grid(row=1, column=1, pady=(0,10))

        # Actions heading
        actions_label = tk.Label(main_frame, text="ACTIONS", font=("Arial", 14, "bold"), bg='white', fg='#333')
        actions_label.pack(pady=(20, 10))

        # Auto attendance inputs
        auto_frame = tk.Frame(main_frame, bg='white')
        auto_frame.pack(pady=5)

        # Subject selection with dropdown
        tk.Label(auto_frame, text="Subject:", font=("Arial", 10), bg='white').grid(row=0, column=0, padx=5, pady=5, sticky='e')
        self.subject_var = tk.StringVar(value="Select Subject")
        subjects = ["artificial_intelligence", "data_science", "machine_learning", "nosql"]
        subject_menu = ttk.Combobox(auto_frame, textvariable=self.subject_var, values=subjects, state="readonly", width=18)
        subject_menu.grid(row=0, column=1, padx=5, pady=5)

        # Duration input
        tk.Label(auto_frame, text="Duration (minutes):", font=("Arial", 10), bg='white').grid(row=0, column=2, padx=5, pady=5, sticky='e')
        self.duration_var = tk.StringVar()
        duration_entry = tk.Entry(auto_frame, textvariable=self.duration_var, font=("Arial", 10), width=10)
        duration_entry.grid(row=0, column=3, padx=5, pady=5)

        # Auto attendance button
        attend_btn = tk.Button(main_frame, text="🎯 Auto Attendance",
                              command=self.automatic_attendance_gui,
                              font=("Arial", 12), bg='#F44336', fg='white',
                              width=25, height=2, relief='raised')
        attend_btn.pack(pady=10)

        # Label for auto attendance
        attend_label = tk.Label(main_frame, text="Start automatic face recognition with selected subject",
                               bg='white', fg='#666', font=("Arial", 9))
        attend_label.pack(pady=(0,20))

        # Rest of the buttons frame
        rest_buttons_frame = tk.Frame(main_frame, bg='white')
        rest_buttons_frame.pack(pady=20)

        # Button 4 - Manual Attendance
        manual_btn = tk.Button(rest_buttons_frame, text="📝 Manual Attendance",
                              command=self.manual_attendance_gui,
                              font=("Arial", 12), bg='#FF9800', fg='white',
                              width=25, height=2, relief='raised')
        manual_btn.grid(row=0, column=0, padx=10, pady=10)

        # Label for button 4
        manual_label = tk.Label(rest_buttons_frame, text="Open manual attendance CSV",
                               bg='white', fg='#666', font=("Arial", 9))
        manual_label.grid(row=1, column=0, pady=(0,20))

        # Button 5 - Registered Students
        students_btn = tk.Button(rest_buttons_frame, text="👥 Registered Students",
                                command=self.show_registered_students_gui,
                                font=("Arial", 12), bg='#9C27B0', fg='white',
                                width=25, height=2, relief='raised')
        students_btn.grid(row=0, column=1, padx=10, pady=10)

        # Label for button 5
        students_label = tk.Label(rest_buttons_frame, text="View all registered students",
                                 bg='white', fg='#666', font=("Arial", 9))
        students_label.grid(row=1, column=1, pady=(0,20))

        # Button 6 - Check Database
        db_btn = tk.Button(rest_buttons_frame, text="📊 Check Database Connection",
                          command=self.check_db_connection,
                          font=("Arial", 11), bg='#009688', fg='white',
                          width=30, height=2, relief='raised')
        db_btn.grid(row=0, column=2, padx=10, pady=10)

        # Label for button 6
        db_label = tk.Label(rest_buttons_frame, text="Test database connectivity",
                           bg='white', fg='#666', font=("Arial", 9))
        db_label.grid(row=1, column=2, pady=(0,10))

    def clear_inputs(self):
        """Clear the enrollment and name input fields"""
        self.enrollment_var.set("")
        self.name_var.set("")

    def train_model_gui(self):
        """Improved GUI handler for training the model - broken down into focused methods"""
        try:
            # Step 1: Validate training requirements
            if not self.validate_training_requirements():
                return

            # Step 2: Choose training type
            training_type = self.show_training_type_dialog()
            if training_type is None:
                return

            # Step 3: Get student specifications if selective training
            specific_name, specific_enrollment = None, None
            if training_type == "selective":
                specific_name, specific_enrollment = self.show_student_selection_dialog()
                if specific_name is None and specific_enrollment is None:
                    return

            # Step 4: Show training preview
            training_data = self.show_training_preview(specific_name, specific_enrollment)
            if training_data is None:
                return

            # Step 5: Backup existing model if selective training
            if training_type == "selective":
                self.backup_existing_model()

            # Step 6: Train with progress indication
            success = self.train_model_with_progress(training_data, specific_name, specific_enrollment)
            if success:
                messagebox.showinfo("Success", "Model trained successfully!")
                self.status_var.set("Model training completed")
            else:
                messagebox.showerror("Error", "Training failed!")
                self.status_var.set("Model training failed")

        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Training Error", f"An unexpected error occurred: {str(e)}")
            self.status_var.set("Training error occurred")

    def validate_training_requirements(self):
        """Validate that training can proceed"""
        self.status_var.set("Validating training requirements...")
        self.root.update()

        # Check training images directory
        if not os.path.exists(TRAINING_IMAGES_DIR):
            messagebox.showerror("Error", "Training images directory not found. Please capture student images first.")
            self.status_var.set("No training images directory found")
            return False

        # Check if there are any images
        image_files = [f for f in os.listdir(TRAINING_IMAGES_DIR) if f.endswith('.jpg')]
        if not image_files:
            messagebox.showerror("Error", "No training images found. Please capture images for students first.")
            self.status_var.set("No training images found")
            return False

        self.status_var.set("Requirements validated")
        return True

    def show_training_type_dialog(self):
        """Show dialog to choose training type - returns 'full' or 'selective' or None"""
        selective_dialog = tk.Toplevel(self.root)
        selective_dialog.title("Training Type Selection")
        selective_dialog.geometry("450x220")
        selective_dialog.configure(bg='#f8f9fa')
        selective_dialog.resizable(False, False)
        selective_dialog.transient(self.root)
        selective_dialog.grab_set()
        selective_dialog.focus()

        # Center the dialog
        selective_dialog.update_idletasks()
        x = (selective_dialog.winfo_screenwidth() // 2) - (selective_dialog.winfo_width() // 2)
        y = (selective_dialog.winfo_screenheight() // 2) - (selective_dialog.winfo_height() // 2)
        selective_dialog.geometry(f"+{x}+{y}")

        training_type = [None]

        def on_full_training():
            training_type[0] = "full"
            selective_dialog.destroy()

        def on_selective_training():
            training_type[0] = "selective"
            selective_dialog.destroy()

        def on_cancel():
            training_type[0] = None
            selective_dialog.destroy()

        # Title
        tk.Label(selective_dialog, text="🤖 Model Training Options", font=("Arial", 14, "bold"),
                bg='#f8f9fa').pack(pady=10)

        # Warning for selective training
        warning_frame = tk.Frame(selective_dialog, bg='#fff3cd', padx=10, pady=5)
        warning_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(warning_frame, text="⚠️ WARNING: Selective training replaces the entire model!",
                font=("Arial", 10, "bold"), bg='#fff3cd', fg='#856404').pack(anchor='w')
        tk.Label(warning_frame, text="Only the selected student will be recognized after training.",
                font=("Arial", 9), bg='#fff3cd', fg='#856404').pack(anchor='w')

        # Options
        tk.Label(selective_dialog, text="Choose training method:", font=("Arial", 12, "bold"),
                bg='#f8f9fa').pack(pady=5)

        btn_frame = tk.Frame(selective_dialog, bg='#f8f9fa')
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="🔄 Full Retraining\n(Use all student images)", command=on_full_training,
                 bg='#4CAF50', fg='white', font=("Arial", 11), width=25).pack(side='left', padx=5)
        tk.Button(btn_frame, text="🎯 Selective Training\n(Single student only)", command=on_selective_training,
                 bg='#FF9800', fg='white', font=("Arial", 11), width=25).pack(side='right', padx=5)

        tk.Button(selective_dialog, text="Cancel", command=on_cancel,
                 bg='#6c757d', fg='white', font=("Arial", 10)).pack(pady=5)

        self.root.wait_window(selective_dialog)
        return training_type[0]

    def show_student_selection_dialog(self):
        """Show dialog to select specific student - returns (name, enrollment) or (None, None)"""
        specific_dialog = tk.Toplevel(self.root)
        specific_dialog.title("Select Student for Training")
        specific_dialog.geometry("450x200")
        specific_dialog.configure(bg='#f8f9fa')
        specific_dialog.resizable(False, False)
        specific_dialog.transient(self.root)
        specific_dialog.grab_set()
        specific_dialog.focus()

        specific_dialog.update_idletasks()
        x = (specific_dialog.winfo_screenwidth() // 2) - (specific_dialog.winfo_width() // 2)
        y = (specific_dialog.winfo_screenheight() // 2) - (specific_dialog.winfo_height() // 2)
        specific_dialog.geometry(f"+{x}+{y}")

        # Variables to store results
        name_input = [None]
        enrollment_input = [None]

        def on_proceed():
            name_val = name_entry.get().strip()
            enrollment_val = enrollment_entry.get().strip()

            if not name_val and not enrollment_val:
                messagebox.showwarning("Input Required", "Please enter either student name or enrollment number!")
                return

            # Basic validation
            if name_val and not name_val.replace(' ', '').isalpha():
                messagebox.showerror("Invalid Input", "Student name should contain only letters and spaces!")
                return

            if enrollment_val and not enrollment_val.isalnum():
                messagebox.showerror("Invalid Input", "Enrollment should contain only alphanumeric characters!")
                return

            name_input[0] = name_val if name_val else None
            enrollment_input[0] = enrollment_val if enrollment_val else None
            specific_dialog.destroy()

        def on_cancel():
            name_input[0] = None
            enrollment_input[0] = None
            specific_dialog.destroy()

        # Title
        tk.Label(specific_dialog, text="👤 Select Student", font=("Arial", 14, "bold"),
                bg='#f8f9fa').pack(pady=10)

        # Input instructions
        tk.Label(specific_dialog, text="Enter student name OR enrollment (one is enough):",
                font=("Arial", 10), bg='#f8f9fa').pack(pady=5)

        input_frame = tk.Frame(specific_dialog, bg='#f8f9fa')
        input_frame.pack(pady=10)

        tk.Label(input_frame, text="Student Name:", bg='#f8f9fa', font=("Arial", 10)).grid(row=0, column=0, padx=5, pady=5, sticky='e')
        name_entry = tk.Entry(input_frame, width=20, font=("Arial", 10))
        name_entry.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(input_frame, text="OR Enrollment:", bg='#f8f9fa', font=("Arial", 10)).grid(row=1, column=0, padx=5, pady=5, sticky='e')
        enrollment_entry = tk.Entry(input_frame, width=20, font=("Arial", 10))
        enrollment_entry.grid(row=1, column=1, padx=5, pady=5)

        button_frame = tk.Frame(specific_dialog, bg='#f8f9fa')
        button_frame.pack(pady=15)
        tk.Button(button_frame, text="Proceed", command=on_proceed, bg='#4CAF50', fg='white',
                 font=("Arial", 10), width=10).pack(side='left', padx=10)
        tk.Button(button_frame, text="Cancel", command=on_cancel, bg='#6c757d', fg='white',
                 font=("Arial", 10), width=10).pack(side='right', padx=10)

        self.root.wait_window(specific_dialog)
        return name_input[0], enrollment_input[0]

    def show_training_preview(self, specific_name=None, specific_enrollment=None):
        """Show preview of what will be trained - returns training data or None"""
        try:
            self.status_var.set("Analyzing training data...")
            self.root.update()

            # Get training data based on selection
            if specific_name or specific_enrollment:
                faces, ids = getImagesAndLabels_specific(TRAINING_IMAGES_DIR, specific_name, specific_enrollment)
                student_count = len(set(ids)) if ids else 0
                image_count = len(faces)
            else:
                faces, ids = getImagesAndLabels(TRAINING_IMAGES_DIR)
                student_count = len(set(ids)) if ids else 0
                image_count = len(faces)

            if len(faces) == 0:
                messagebox.showerror("No Data", f"No training images found for the {'selected student' if specific_name or specific_enrollment else 'available students'}!")
                return None

            # Create preview dialog
            preview_dialog = tk.Toplevel(self.root)
            preview_dialog.title("Training Data Preview")
            preview_dialog.geometry("500x300")
            preview_dialog.configure(bg='#f8f9fa')
            preview_dialog.resizable(False, False)
            preview_dialog.transient(self.root)
            preview_dialog.grab_set()
            preview_dialog.focus()

            preview_dialog.update_idletasks()
            x = (preview_dialog.winfo_screenwidth() // 2) - (preview_dialog.winfo_width() // 2)
            y = (preview_dialog.winfo_screenheight() // 2) - (preview_dialog.winfo_height() // 2)
            preview_dialog.geometry(f"+{x}+{y}")

            result = [faces, ids]

            def on_confirm():
                preview_dialog.destroy()

            def on_cancel():
                result[0] = None
                preview_dialog.destroy()

            # Title
            title = f"📊 {'Selective' if specific_name or specific_enrollment else 'Full'} Training Preview"
            tk.Label(preview_dialog, text=title, font=("Arial", 14, "bold"),
                    bg='#f8f9fa').pack(pady=10)

            # Data summary
            info_frame = tk.Frame(preview_dialog, bg='#e8f5e8', padx=20, pady=10)
            info_frame.pack(fill='x', padx=20, pady=5)

            tk.Label(info_frame, text=f"📁 Images to train: {image_count}", font=("Arial", 11),
                    bg='#e8f5e8').pack(anchor='w', pady=2)
            tk.Label(info_frame, text=f"👥 Students to recognize: {student_count}", font=("Arial", 11),
                    bg='#e8f5e8').pack(anchor='w', pady=2)

            if specific_name or specific_enrollment:
                student_info = specific_name or specific_enrollment
                tk.Label(info_frame, text=f"🎯 Selected student: {student_info}", font=("Arial", 11, "bold"),
                        bg='#e8f5e8').pack(anchor='w', pady=2)

            # Warning for selective training
            if specific_name or specific_enrollment:
                warning_frame = tk.Frame(preview_dialog, bg='#fff3cd', padx=20, pady=5)
                warning_frame.pack(fill='x', padx=20, pady=5)
                tk.Label(warning_frame, text="⚠️ This will replace the existing model!",
                        font=("Arial", 10, "bold"), bg='#fff3cd', fg='#856404').pack(anchor='w')
                tk.Label(warning_frame, text="Only the selected student will be recognized after training.",
                        font=("Arial", 9), bg='#fff3cd', fg='#856404').pack(anchor='w')

            # Buttons
            button_frame = tk.Frame(preview_dialog, bg='#f8f9fa')
            button_frame.pack(pady=20)
            tk.Button(button_frame, text="🚀 Start Training", command=on_confirm, bg='#4CAF50', fg='white',
                     font=("Arial", 11), width=15).pack(side='left', padx=10)
            tk.Button(button_frame, text="Cancel", command=on_cancel, bg='#6c757d', fg='white',
                     font=("Arial", 10), width=10).pack(side='right', padx=10)

            self.root.wait_window(preview_dialog)
            return tuple(result) if result[0] is not None else None

        except Exception as e:
            messagebox.showerror("Preview Error", f"Failed to analyze training data: {str(e)}")
            return None

    def backup_existing_model(self):
        """Create backup of existing model before selective training"""
        if os.path.exists(TRAINNER_YML):
            try:
                backup_path = TRAINNER_YML + '.backup'
                import shutil
                shutil.copy2(TRAINNER_YML, backup_path)
                self.status_var.set("Existing model backed up")
                print(f"Model backup created at: {backup_path}")
            except Exception as e:
                print(f"Warning: Could not backup existing model: {e}")
        else:
            print("No existing model to backup")

    def train_model_with_progress(self, training_data, specific_name=None, specific_enrollment=None):
        """Train the model with progress indication"""
        try:
            faces, ids = training_data

            self.status_var.set("Initializing training...")
            self.root.update()

            # Create progress dialog
            progress_dialog = tk.Toplevel(self.root)
            progress_dialog.title("Training Progress")
            progress_dialog.geometry("400x200")
            progress_dialog.configure(bg='#f8f9fa')
            progress_dialog.resizable(False, False)
            progress_dialog.transient(self.root)
            progress_dialog.grab_set()

            progress_dialog.update_idletasks()
            x = (progress_dialog.winfo_screenwidth() // 2) - (progress_dialog.winfo_width() // 2)
            y = (progress_dialog.winfo_screenheight() // 2) - (progress_dialog.winfo_height() // 2)
            progress_dialog.geometry(f"+{x}+{y}")

            # Progress UI
            tk.Label(progress_dialog, text="🤖 AI Model Training in Progress...",
                    font=("Arial", 12, "bold"), bg='#f8f9fa').pack(pady=10)

            progress_var = tk.DoubleVar()
            progress_bar = ttk.Progressbar(progress_dialog, variable=progress_var,
                                         maximum=100, length=300, mode='determinate')
            progress_bar.pack(pady=10)

            status_label = tk.Label(progress_dialog, text="Preparing training data...",
                                  font=("Arial", 10), bg='#f8f9fa')
            status_label.pack(pady=5)

            def update_progress(percentage, message):
                progress_var.set(percentage)
                status_label.config(text=message)
                self.root.update()

            # Training in background
            def train_background():
                try:
                    update_progress(10, "Analyzing dataset...")

                    # Analyze dataset
                    students, counts = np.unique(ids, return_counts=True)
                    student_info = "\n".join([f"Student {sid}: {count} images" for sid, count in zip(students, counts)])

                    update_progress(30, "Loading face recognition model...")

                    # Initialize recognizer
                    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)

                    update_progress(50, "Processing training images...")

                    # Prepare training data
                    id_array = np.array(ids, dtype=np.int32)

                    update_progress(70, f"Training on {len(faces)} faces from {len(students)} student(s)...")

                    # Train the model
                    recognizer.train(faces, id_array)

                    update_progress(90, "Saving trained model...")

                    # Ensure directory exists and save
                    os.makedirs(os.path.dirname(TRAINNER_YML), exist_ok=True)
                    recognizer.save(TRAINNER_YML)

                    update_progress(100, "Training completed successfully!")

                    # Show completion message
                    completion_msg = f"""
✅ Model Training Complete!

📊 Training Summary:
• Images processed: {len(faces)}
• Students trained: {len(students)}
• Model saved: {TRAINNER_YML}

{student_info}
"""
                    messagebox.showinfo("Training Complete", completion_msg)

                    progress_dialog.destroy()

                except Exception as e:
                    progress_dialog.destroy()
                    raise e

            # Start training in thread
            training_thread = threading.Thread(target=train_background, daemon=True)
            training_thread.start()

            # Wait for thread with periodic updates
            while training_thread.is_alive():
                self.root.after(100, lambda: None)  # Allow GUI updates
                time.sleep(0.1)

            training_thread.join()
            return True

        except Exception as e:
            messagebox.showerror("Training Failed", f"Model training failed: {str(e)}")
            return False

    def take_images_gui(self):
        """GUI handler for taking student images"""
        enrollment = self.enrollment_var.get().strip()
        name = self.name_var.get().strip()

        if not enrollment:
            messagebox.showerror("Error", "Please enter enrollment number!")
            self.status_var.set("Enrollment required")
            return

        if not name:
            messagebox.showerror("Error", "Please enter student name!")
            self.status_var.set("Name required")
            return

        # Validate against registered students before capturing
        self.status_var.set("Validating student details...")
        self.root.update()

        try:
            conn, error = get_db_connection()
            if not conn:
                raise Exception(f"Database connection failed: {error}")

            cursor = conn.cursor()
            try:
                # Check if enrollment exists
                cursor.execute("SELECT name FROM student_info WHERE enrollment = %s", (enrollment.strip(),))
                result = cursor.fetchone()
                if not result:
                    messagebox.showerror("Validation Error", f"No student found with enrollment number '{enrollment}'")
                    self.status_var.set("Student not registered")
                    return

                # Check if name matches
                registered_name = result['name']  # Assuming MySQL dict-style result
                if registered_name.lower().strip() != name.lower().strip():
                    messagebox.showerror("Validation Error", f"Name mismatch! Registered name is '{registered_name}'")
                    self.status_var.set("Name mismatch")
                    return
            finally:
                cursor.close()
                conn.close()

            self.status_var.set(f"Preparing to take images for {name} ({enrollment})...")
            self.root.update()

            if not os.path.exists(TRAINING_IMAGES_DIR):
                os.makedirs(TRAINING_IMAGES_DIR, exist_ok=True)

            self.status_var.set(f"Taking images for {name} ({enrollment})...")
            self.root.update()

            take_img(enrollment, name)  # This will still validate internally, but we do it earlier
            messagebox.showinfo("Success", f"Images captured successfully for {name} ({enrollment})")
            self.status_var.set("Images captured successfully")
            # Clear inputs after successful capture
            self.clear_inputs()
        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Error", f"Failed to capture images: {str(e)}")
            self.status_var.set(f"Error capturing images: {str(e)}")

    def automatic_attendance_gui(self):
        """GUI handler for automatic attendance"""
        if not os.path.exists(TRAINNER_YML):
            messagebox.showerror("Error", "Trained model not found. Please train the model first.")
            return

        # Get subject from dropdown
        subject = self.subject_var.get()
        if subject == "Select Subject":
            messagebox.showerror("Error", "Please select a subject!")
            self.status_var.set("Subject required")
            return

        # Get duration from entry
        duration_str = self.duration_var.get().strip()
        if not duration_str:
            messagebox.showerror("Error", "Please enter duration in minutes!")
            self.status_var.set("Duration required")
            return

        try:
            duration = int(duration_str)
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number for duration!")
            self.status_var.set("Invalid duration")
            return

        # Test webcam before starting
        self.status_var.set("Checking camera availability...")
        self.root.update()

        import cv2
        test_cam = cv2.VideoCapture(0)
        if not test_cam.isOpened():
            messagebox.showerror("Camera Error", "No camera detected! Please ensure your webcam is connected and accessible.")
            self.status_var.set("Camera not available")
            return

        test_cam.release()
        cv2.destroyAllWindows()

        self.status_var.set("Starting automatic attendance...")
        self.root.update()

        # Run directly (will temporarily freeze GUI during attendance)
        try:
            self.status_var.set("Starting automatic attendance...")
            self.root.update()
            automatic_attendance(subject, duration)
            self.status_var.set("Automatic attendance completed")
        except Exception as e:
            print(f"Error in automatic attendance: {str(e)}")
            messagebox.showerror("Error", f"Automatic attendance failed: {str(e)}")
            self.status_var.set("Automatic attendance error")

    def open_directories(self):
        """Open important directories"""
        directories = {
            "Training Images": TRAINING_IMAGES_DIR,
            "Student Details": STUDENT_DETAILS_DIR,
            "Attendance Data": ATTENDANCE_ROOT,
        }

        try:
            for name, path in directories.items():
                if os.path.exists(path):
                    os.startfile(path)
                else:
                    os.makedirs(path, exist_ok=True)
                    os.startfile(path)

            messagebox.showinfo("Success", "Directories opened successfully!")
            self.status_var.set("Directories opened")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open directories: {str(e)}")
            self.status_var.set("Failed to open directories")

    def toggle_fullscreen(self, event=None):
        """Toggle fullscreen mode"""
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)

    def on_closing(self):
        """Handle application closing"""
        if messagebox.askokcancel("Quit", "Do you want to quit the application?"):
            self.is_running = False
            # Wait for any running threads
            if self.current_thread and self.current_thread.is_alive():
                self.status_var.set("Waiting for task to complete...")
                self.current_thread.join(timeout=5)

            self.root.quit()

    def select_subject(self):
        """Show subject selection dialog and return selected subject"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Subject")
        dialog.geometry("300x250")
        dialog.configure(bg='#f0f0f0')
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        # Center the dialog
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (dialog.winfo_width() // 2)
        y = (dialog.winfo_screenheight() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f"+{x}+{y}")

        # Label
        tk.Label(dialog, text="Select Subject for Attendance:", font=("Arial", 12, "bold"),
                bg='#f0f0f0').pack(pady=10)

        # Subject list
        subjects = ["artificial_intelligence", "data_science", "machine_learning", "nosql"]

        # Variable to store selection
        selected_subject = tk.StringVar()

        # Create radio buttons for each subject
        for subject in subjects:
            rb = ttk.Radiobutton(dialog, text=subject.replace('_', ' ').title(),
                                variable=selected_subject, value=subject)
            rb.pack(anchor='w', padx=20, pady=2)

        # OK and Cancel buttons
        button_frame = tk.Frame(dialog, bg='#f0f0f0')
        button_frame.pack(pady=20)

        result = None

        def on_ok():
            nonlocal result
            if selected_subject.get():
                result = selected_subject.get()
                dialog.destroy()
            else:
                messagebox.showwarning("Selection Required", "Please select a subject.")

        def on_cancel():
            nonlocal result
            result = None
            dialog.destroy()

        ttk.Button(button_frame, text="OK", command=on_ok).pack(side='left', padx=10)
        ttk.Button(button_frame, text="Cancel", command=on_cancel).pack(side='right', padx=10)

        # Wait for dialog to close
        self.root.wait_window(dialog)
        return result

    def run_automatic_attendance(self, subject, duration):
        """Run automatic attendance in a separate thread"""
        try:
            automatic_attendance(subject, duration)
            self.status_var.set("Automatic attendance completed")
        except Exception as e:
            print(f"Error in automatic attendance: {e}")
            self.status_var.set("Automatic attendance error")

    def manual_attendance_gui(self):
        """GUI handler for manual attendance - open subject CSV for editing"""
        subject = self.select_subject()
        if subject is None:
            self.status_var.set("No subject selected - operation cancelled")
            return

        subject_dir = os.path.join(BASE_DIR, "Attendance_management", "Attendance", subject)
        csv_file = os.path.join(subject_dir, f"{subject}.csv")

        if not os.path.exists(csv_file):
            # Create empty CSV if it doesn't exist
            try:
                os.makedirs(subject_dir, exist_ok=True)
                with open(csv_file, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Enrollment', 'Name', 'Date', 'Time'])
                self.status_var.set(f"Created empty {subject}.csv for manual entry")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to create CSV: {str(e)}")
                self.status_var.set("Failed to create attendance CSV")
                return

        self.status_var.set(f"Opening {subject}.csv for manual attendance...")

        try:
            os.startfile(csv_file)
            self.status_var.set(f"{subject}.csv opened for manual attendance")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open CSV file: {str(e)}")
            self.status_var.set("Failed to open manual attendance CSV")

    def show_registered_students_gui(self):
        """GUI handler for showing registered students"""
        self.status_var.set("Loading registered students...")

        # Create a new window
        students_window = tk.Toplevel(self.root)
        students_window.title("Registered Students")
        students_window.geometry("900x500")
        students_window.configure(bg='#f0f0f0')

        # Center the window
        students_window.update_idletasks()
        x = (students_window.winfo_screenwidth() // 2) - (students_window.winfo_width() // 2)
        y = (students_window.winfo_screenheight() // 2) - (students_window.winfo_height() // 2)
        students_window.geometry(f"+{x}+{y}")

        # Title label
        tk.Label(students_window, text="Registered Students", font=("Arial", 16, "bold"),
                bg='#f0f0f0').pack(pady=10)

        # Create Treeview
        tree = ttk.Treeview(students_window)
        tree.pack(expand=True, fill='both', padx=20, pady=5)

        # Define columns
        columns = ('Enrollment', 'Name', 'Email', 'Parent Email', 'Contact')
        tree['columns'] = columns
        tree.heading('#0', text='')
        tree.column('#0', width=0, stretch=tk.NO)

        # Set column headings and widths
        column_widths = {'Enrollment': 100, 'Name': 150, 'Email': 200, 'Parent Email': 200, 'Contact': 120}
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=column_widths[col], anchor=tk.W)

        # Add scrollbar
        scrollbar = ttk.Scrollbar(students_window, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        try:
            # Get student data from database
            conn, error = get_db_connection()
            if not conn:
                messagebox.showerror("Database Error", f"Failed to connect to database: {error}")
                students_window.destroy()
                return

            cursor = conn.cursor()
            try:
                # For MySQL it's 'name', for others it's row[0], but dict cursor should work
                cursor.execute("SELECT enrollment, name, email, parent_email, contact_number FROM student_info ORDER BY name")
                students = cursor.fetchall()

                # Insert data into treeview
                count = 0
                if hasattr(conn, 'get_server_info'):  # MySQL (dict cursor)
                    for student in students:
                        tree.insert('', tk.END, values=(
                            student['enrollment'],
                            student['name'],
                            student['email'],
                            student['parent_email'],
                            student['contact_number']
                        ))
                        count += 1
                else:  # SQLite (tuple)
                    for student in students:
                        tree.insert('', tk.END, values=(
                            student[0],  # enrollment
                            student[1],  # name
                            student[2],  # email
                            student[3],  # parent_email
                            student[4]   # contact_number
                        ))
                        count += 1

            finally:
                cursor.close()
                conn.close()

            # Status update
            if count > 0:
                self.status_var.set(f"Displayed {count} registered students")
                tk.Label(students_window, text=f"Total Students: {count}", font=("Arial", 10),
                        bg='#f0f0f0').pack(pady=5)
            else:
                self.status_var.set("No registered students found")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load students: {str(e)}")
            students_window.destroy()
            self.status_var.set("Failed to load students")

        # Close button
        ttk.Button(students_window, text="Close", command=students_window.destroy).pack(pady=10)

    def check_db_connection(self):
        """Check database connection"""
        self.status_var.set("Checking database connection...")
        self.root.update()

        try:
            conn, error = get_db_connection()
            if conn:
                conn.close()
                messagebox.showinfo("Success", "Database connection is working!")
                self.status_var.set("Database connection verified")
            else:
                messagebox.showwarning("Connection Issue", f"Database connection failed: {error}")
                self.status_var.set("Database connection failed")
        except Exception as e:
            messagebox.showerror("Error", f"Database check failed: {str(e)}")
            self.status_var.set("Database check failed")

    def open_directories(self):
        """Open important directories"""
        directories = {
            "Training Images": TRAINING_IMAGES_DIR,
            "Student Details": STUDENT_DETAILS_DIR,
            "Attendance Data": ATTENDANCE_ROOT,
        }

        try:
            for name, path in directories.items():
                if os.path.exists(path):
                    os.startfile(path)
                else:
                    os.makedirs(path, exist_ok=True)
                    os.startfile(path)

            messagebox.showinfo("Success", "Directories opened successfully!")
            self.status_var.set("Directories opened")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open directories: {str(e)}")
            self.status_var.set("Failed to open directories")


# Main function to run tkinter GUI
def main():
    """Main function to start the tkinter GUI"""
    try:
        # Ensure directories exist
        ensure_initial_files()

        # Display startup info
        print("Starting AI-Based Student Attendance System...")
        print("Loading tkinter GUI interface...")

        # Create and run the GUI
        app = AttendanceSystem()
        print("GUI interface loaded successfully.")
        print("AI-Based Student Attendance System is ready!")
        print("Close the window to exit.")
        app.root.mainloop()

    except Exception as e:
        print(f"Error starting GUI: {e}")
        import traceback
        traceback.print_exc()


# Script entry point
if __name__ == '__main__':
    main()
