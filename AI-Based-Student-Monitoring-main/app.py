import os
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
import pandas as pd
import glob
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import csv
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import shared configuration
from config import (
    BASE_DIR, STUDENT_DETAILS_CSV, ATTENDANCE_ROOT,
    STUDENT_CSV_HEADERS, ATTENDANCE_CSV_HEADERS,
    get_db_connection, sync_csv_to_db, sync_db_to_csv,
    validate_student, get_student_info, ensure_directories
)
from db import init_schema, get_connection

app = Flask(__name__, template_folder='templates', static_folder='static')
init_schema()

# Security configurations from environment variables
app.secret_key = os.getenv('SECRET_KEY', 'ai_based_student_monitoring_secret_key_2024')
app.config['SESSION_COOKIE_SECURE'] = os.getenv('SESSION_COOKIE_SECURE', 'False').lower() == 'true'
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

# Ensure all directories exist
ensure_directories()

############################## HELPER FUNCTIONS ################################
def update_csv_after_update(enrollment, name, email, parent_email, contact_number):
    """Update CSV file after student update to maintain consistency"""
    try:
        if os.path.exists(STUDENT_DETAILS_CSV):
            df = pd.read_csv(STUDENT_DETAILS_CSV)
            # Update the row with matching enrollment
            mask = df['Enrollment'].astype(str) == str(enrollment)
            if mask.any():
                df.loc[mask, 'Name'] = name
                df.loc[mask, 'Email ID'] = email
                df.loc[mask, "Parent's Email"] = parent_email
                df.loc[mask, 'Contact Number'] = contact_number
                df.to_csv(STUDENT_DETAILS_CSV, index=False)
                print(f"CSV updated for student {name}")
    except Exception as e:
        print(f"Error updating CSV: {e}")

def update_csv_after_delete(enrollment):
    """Update CSV file after student deletion to maintain consistency"""
    try:
        if os.path.exists(STUDENT_DETAILS_CSV):
            df = pd.read_csv(STUDENT_DETAILS_CSV)
            # Remove the row with matching enrollment
            mask = df['Enrollment'].astype(str) != str(enrollment)
            df_filtered = df[mask]
            df_filtered.to_csv(STUDENT_DETAILS_CSV, index=False)
            print(f"Student with enrollment {enrollment} removed from CSV")
    except Exception as e:
        print(f"Error updating CSV after delete: {e}")

############################## HOME PAGE ################################


@app.route('/', methods=['GET'])
def home():
    if 'admin_logged_in' in session:
        return render_template('home.html', button='logout')
    else:
        return render_template('home.html', button='admin_login')


############################## MAIN PY INTERFACE PAGE ################################
@app.route('/main_py_interface', methods=['GET'])
def main_py_interface():
    return render_template('main_interface.html')

############################## LAUNCH MAIN.PY (START TKINTER GUI) ################################
@app.route('/launch_main_py', methods=['POST'])
def launch_main_py():
    """Launch the main.py tkinter GUI using os.startfile for Windows GUI apps."""
    try:
        import platform

        main_py_path = os.path.join(BASE_DIR, 'main.py')

        if not os.path.exists(main_py_path):
            flash(f'Error: main.py not found at {main_py_path}', 'error')
            return {'success': False, 'message': 'main.py file not found'}, 500

        # Launch main.py using subprocess.Popen to run the Python script
        import subprocess
        subprocess.Popen(['python', main_py_path], cwd=BASE_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("Launched main.py using subprocess.Popen")

        # The tkinter GUI will run independently, so we just send success response
        flash('Main.py GUI launched successfully! The desktop application should open shortly.', 'success')
        print("GUI launch request processed successfully")

    except Exception as e:
        print(f"Error launching main.py GUI: {e}")
        import traceback
        traceback.print_exc()
        flash(f'Error launching GUI: {str(e)}', 'error')

    # Return JSON response for AJAX
    return {'success': True}, 200


############################## STUDENT FORM PAGE ################################
@app.route('/studentform', methods=['GET', 'POST'])
def studentform():
    if request.method == 'POST':
        # Get form data
        name = request.form.get('name', '').strip()
        enrollment = request.form.get('enrollment', '').strip()
        email = request.form.get('email', '').strip()
        parent_email = request.form.get('parent_email', '').strip()
        contact_number = request.form.get('contact_number', '').strip()

        # Basic validation
        errors = []
        if not name or len(name) < 2:
            errors.append('Name must be at least 2 characters long.')
        if not enrollment or not enrollment.isdigit():
            errors.append('Enrollment must be a valid number.')
        if not email or '@gmail.com' not in email:
            errors.append('Please enter a valid email address.')
        if not parent_email or '@gmail.com' not in parent_email:
            errors.append('Please enter a valid parent email address.')
        if not contact_number or not contact_number.isdigit() or len(contact_number) < 10:
            errors.append('Please enter a valid contact number (at least 10 digits).')

        if errors:
            return render_template('studentform.html', errors=errors, form_data=request.form)

        # Try to insert data into database
        try:
            conn = get_connection()
            cur = conn.cursor()
            try:
                # Check if it's MySQL or SQLite
                if hasattr(conn, 'get_server_info'):  # MySQL
                    cur.execute('INSERT INTO student_info (name, enrollment, email, parent_email, contact_number) VALUES (%s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE name=VALUES(name), email=VALUES(email), parent_email=VALUES(parent_email), contact_number=VALUES(contact_number)',
                                (name, enrollment, email, parent_email, contact_number))
                else:  # SQLite
                    cur.execute('INSERT OR REPLACE INTO student_info (id, name, enrollment, email, parent_email, contact_number) VALUES ((SELECT id FROM student_info WHERE enrollment = ?), ?, ?, ?, ?, ?)',
                                (enrollment, name, enrollment, email, parent_email, contact_number))
                conn.commit()
                print(f"Student {name} added to database")
            finally:
                cur.close()
        except Exception as e:
            print(f"Database insert failed: {e}")
            errors.append('Failed to save to database. Data will be saved to CSV only.')

        # Always append data to CSV file (always inside project directory)
        try:
            data = {'Name': name, 'Enrollment': enrollment, 'Email ID': email,
                    "Parent's Email": parent_email, 'Contact Number': contact_number}
            file_path = STUDENT_DETAILS_CSV
            file_exists = os.path.isfile(file_path)
            with open(file_path, 'a', newline='') as csv_file:
                fieldnames = ['Name', 'Enrollment', 'Email ID',
                              "Parent's Email", 'Contact Number']
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                writer.writerow(data)
            print(f"Student {name} added to CSV")
        except Exception as e:
            print(f"CSV write failed: {e}")
            errors.append('Failed to save to CSV file.')

        if not errors:
            # Note: Images should already be captured and model trained before form submission
            # The frontend ensures this workflow is followed
            flash('Student information submitted successfully! Face recognition setup was completed.', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            return render_template('studentform.html', errors=errors, form_data=request.form)
    else:
        return render_template('studentform.html')


############################## ADMIN LOGIN PAGE ################################
@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        # check if the username and password are correct
        if username == 'admin' and password == 'admin123':
            session['admin_logged_in'] = True
            session.modified = True  # Force session to save
            print(f"Login successful for {username}, session set: {session.get('admin_logged_in')}")
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid username or password', 'error')
            print(f"Login failed for {username}")

    return render_template('admin_login.html')


############################## STUDENT INFO PAGE ################################
@app.route('/admin_dashboard')
def admin_dashboard():
    # check if admin is logged in
    print(f"Checking session in admin_dashboard: {session.get('admin_logged_in')}")
    if not session.get('admin_logged_in'):
        print("Session not found, redirecting to login")
        return redirect(url_for('admin_login'))

    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('SELECT name, enrollment, email, parent_email, contact_number FROM student_info')
            results = cursor.fetchall()
            # Convert results to tuples for template compatibility
            data = []
            for row in results:
                if hasattr(conn, 'get_server_info'):  # MySQL
                    data.append((row['name'], row['enrollment'], row['email'], row['parent_email'], row['contact_number']))
                else:  # SQLite
                    data.append((row[0], row[1], row[2], row[3], row[4]))
        finally:
            cursor.close()
        conn.close()
        print(f"Database query successful, found {len(data)} students")
    except Exception as e:
        print(f"Database error: {e}")
        # Fallback to CSV
        if os.path.exists(STUDENT_DETAILS_CSV):
            df = pd.read_csv(STUDENT_DETAILS_CSV)
            data = [(row['Name'], row['Enrollment'], row['Email ID'], row["Parent's Email"], row['Contact Number']) for _, row in df.iterrows()]
            print(f"Fallback to CSV, found {len(data)} students")
        else:
            data = []

    return render_template('admin_dashboard.html', students=data)


@app.route('/add_student', methods=['POST'])
def add_student():
    # check if admin is logged in
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))

    name = request.form['name']
    enrollment = request.form['enrollment']
    email = request.form['email']
    parent_email = request.form['parent_email']
    contact_number = request.form['contact_number']

    # Try to insert into database
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            # Check if it's MySQL or SQLite
            if hasattr(conn, 'get_server_info'):  # MySQL
                cursor.execute('INSERT INTO student_info (name, enrollment, email, parent_email, contact_number) VALUES (%s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE name=VALUES(name), email=VALUES(email), parent_email=VALUES(parent_email), contact_number=VALUES(contact_number)',
                               (name, enrollment, email, parent_email, contact_number))
            else:  # SQLite
                cursor.execute('INSERT OR REPLACE INTO student_info (id, name, enrollment, email, parent_email, contact_number) VALUES ((SELECT id FROM student_info WHERE enrollment = ?), ?, ?, ?, ?, ?)',
                               (enrollment, name, enrollment, email, parent_email, contact_number))
            conn.commit()
            print(f"Student {name} added to database")
        finally:
            cursor.close()
        conn.close()
    except Exception as e:
        print(f"Database insert failed: {e}")

    # Always append to CSV file
    data = {'Name': name, 'Enrollment': enrollment, 'Email ID': email,
            "Parent's Email": parent_email, 'Contact Number': contact_number}
    file_path = STUDENT_DETAILS_CSV
    file_exists = os.path.isfile(file_path)
    with open(file_path, 'a', newline='') as csv_file:
        fieldnames = ['Name', 'Enrollment', 'Email ID',
                      "Parent's Email", 'Contact Number']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)
    print(f"Student {name} added to CSV")

@app.route('/update_student/<enrollment>', methods=['POST'])
def update_student(enrollment):
    print(f"ROUTE CALLED: update_student with enrollment='{enrollment}'")
    # check if admin is logged in
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))

    # Keep enrollment as string since it's stored as VARCHAR in database
    enrollment_str = str(enrollment).strip()
    print(f"Update request for enrollment: '{enrollment_str}'")

    # get form data
    name = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip()
    parent_email = request.form.get('parent_email', '').strip()
    contact_number = request.form.get('contact_number', '').strip()

    print(f"Form data - Name: '{name}', Email: '{email}', Parent Email: '{parent_email}', Contact: '{contact_number}'")

    # Basic validation
    if not name or not email or not parent_email or not contact_number:
        flash('All fields are required.', 'error')
        return redirect(url_for('admin_dashboard'))

    # update student info in the database
    print("Getting database connection...")
    try:
        conn = get_connection()
        print(f"Database connection successful: {conn is not None}")
        cursor = conn.cursor()
        try:
            # First check if student exists
            if hasattr(conn, 'get_server_info'):  # MySQL
                cursor.execute('SELECT COUNT(*) as COUNT FROM student_info WHERE enrollment = %s', (enrollment_str,))
                count_result = cursor.fetchone()
                count = count_result['COUNT']
            else:  # SQLite
                cursor.execute('SELECT COUNT(*) as COUNT FROM student_info WHERE enrollment = ?', (enrollment_str,))
                count_result = cursor.fetchone()
                count = count_result[0]

            print(f"Student count check result: {count}")
            if count == 0:
                flash('Student not found.', 'error')
                return redirect(url_for('admin_dashboard'))

            # Debug: Check what enrollment values exist in database
            if hasattr(conn, 'get_server_info'):  # MySQL
                cursor.execute('SELECT enrollment FROM student_info')
                all_enrollments = cursor.fetchall()
                enrollment_list = [row['enrollment'] for row in all_enrollments]
            else:  # SQLite
                cursor.execute('SELECT enrollment FROM student_info')
                all_enrollments = cursor.fetchall()
                enrollment_list = [row[0] for row in all_enrollments]

            print(f"All enrollments in database: {enrollment_list}")
            print(f"Looking for enrollment: '{enrollment_str}' (type: {type(enrollment_str)})")

            # Update the student
            print(f"About to execute UPDATE query...")
            if hasattr(conn, 'get_server_info'):  # MySQL
                cursor.execute(
                    'UPDATE student_info SET name=%s, email=%s, parent_email=%s, contact_number=%s WHERE enrollment=%s',
                    (name, email, parent_email, contact_number, enrollment_str)
                )
                rowcount = cursor.rowcount
            else:  # SQLite
                cursor.execute(
                    'UPDATE student_info SET name=?, email=?, parent_email=?, contact_number=? WHERE enrollment=?',
                    (name, email, parent_email, contact_number, enrollment_str)
                )
                rowcount = cursor.rowcount

            print(f"Update query executed, rowcount: {rowcount}")
            if rowcount == 0:
                print("No rows affected by UPDATE")
                flash('Student not found or no changes made.', 'error')
            else:
                print(f"Successfully updated {rowcount} row(s)")
                flash('Student updated successfully!', 'success')
                # Update CSV file to maintain consistency
                update_csv_after_update(enrollment_str, name, email, parent_email, contact_number)

            print("Committing transaction...")
            conn.commit()
            print("Transaction committed")
        finally:
            cursor.close()
    except Exception as e:
        import traceback
        print(f"Database update failed: {e}")
        print("Full traceback:")
        traceback.print_exc()
        flash('Error updating student information.', 'error')
    finally:
        if 'conn' in locals():
            conn.close()

    return redirect(url_for('admin_dashboard'))

@app.route('/delete_student/<enrollment>', methods=['POST'])
def delete_student(enrollment):
    # check if admin is logged in
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))

    # Keep enrollment as string since it's stored as VARCHAR in database
    enrollment_str = str(enrollment).strip()

    # Get student info before deletion to delete associated images
    student_name = None
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            # First get student info for image deletion
            if hasattr(conn, 'get_server_info'):  # MySQL
                cursor.execute('SELECT name FROM student_info WHERE enrollment = %s', (enrollment_str,))
                result = cursor.fetchone()
                if result:
                    student_name = result['name']

                # Check if student exists
                cursor.execute('SELECT COUNT(*) as COUNT FROM student_info WHERE enrollment = %s', (enrollment_str,))
                count_result = cursor.fetchone()
                count = count_result['COUNT']
            else:  # SQLite
                cursor.execute('SELECT name FROM student_info WHERE enrollment = ?', (enrollment_str,))
                result = cursor.fetchone()
                if result:
                    student_name = result[0]

                # Check if student exists
                cursor.execute('SELECT COUNT(*) as COUNT FROM student_info WHERE enrollment = ?', (enrollment_str,))
                count_result = cursor.fetchone()
                count = count_result[0]

            if count == 0:
                flash('Student not found.', 'error')
                return redirect(url_for('admin_dashboard'))

            # Delete the student
            if hasattr(conn, 'get_server_info'):  # MySQL
                cursor.execute('DELETE FROM student_info WHERE enrollment=%s', (enrollment_str,))
                rowcount = cursor.rowcount
            else:  # SQLite
                cursor.execute('DELETE FROM student_info WHERE enrollment=?', (enrollment_str,))
                rowcount = cursor.rowcount

            if rowcount == 0:
                flash('Student not found.', 'error')
            else:
                flash('Student deleted successfully!', 'success')
                # Update CSV file to maintain consistency
                update_csv_after_delete(enrollment_str)

            conn.commit()
        finally:
            cursor.close()
    except Exception as e:
        print(f"Database delete failed: {e}")
        flash('Error deleting student.', 'error')
    finally:
        if 'conn' in locals():
            conn.close()

    # Delete associated images from TrainingImages folder
    if student_name:
        try:
            training_images_dir = os.path.join(BASE_DIR, 'TrainingImages')
            if os.path.exists(training_images_dir):
                # Find and delete all images matching the pattern: name.enrollment.*.jpg
                pattern = f"{student_name}.{enrollment_str}."
                deleted_count = 0

                for filename in os.listdir(training_images_dir):
                    if filename.startswith(pattern) and filename.endswith('.jpg'):
                        file_path = os.path.join(training_images_dir, filename)
                        try:
                            os.remove(file_path)
                            deleted_count += 1
                            print(f"Deleted image: {filename}")
                        except Exception as e:
                            print(f"Error deleting image {filename}: {e}")

                if deleted_count > 0:
                    print(f"Successfully deleted {deleted_count} images for student {student_name} (Enrollment: {enrollment_str})")
                else:
                    print(f"No images found to delete for student {student_name} (Enrollment: {enrollment_str})")

                # 🔥 Retrain model after deleting images
                try:
                    import training  # training.py file
                    training.trainimg()
                    print("Model retrained successfully after student deletion")
                except Exception as e:
                    print(f"Warning: Could not retrain model after deletion: {e}")
        except Exception as e:
            print(f"Error deleting associated images: {e}")
            # Don't show error to user as the main deletion was successful

    return redirect(url_for('admin_dashboard'))




@app.route('/logout', methods=['GET', 'POST'])
def logout():
    session.pop('admin_logged_in', None)
    return redirect(url_for('home'))


############################## STUDENT SUBJECT-WISE ATTENDANCE PAGE ################################
@app.route('/studentattendance', methods=['GET'])
def studentattendance():
    return render_template('student_attendance.html')


############################## SUBJECT ATTENDANCE PROCESSING ################################
def process_subject_attendance(subject_code):
    """Process attendance for a given subject and store in database."""
    try:
        # Specify the directory path where the csv files are located
        student_details_dir = os.path.join(BASE_DIR, "StudentDetails")
        attendance_dir = os.path.join(BASE_DIR, "Attendance_management", "Attendance", subject_code)

        # Check if directories exist
        if not os.path.exists(student_details_dir) or not os.path.exists(attendance_dir):
            raise FileNotFoundError(f"Required directories for {subject_code} not found")

        # Get a list of all csv files in the directories
        student_details_files = [os.path.join(student_details_dir, f) for f in os.listdir(
            student_details_dir) if f.endswith('.csv')]
        attendance_files = [os.path.join(attendance_dir, f)
                            for f in os.listdir(attendance_dir) if f.endswith('.csv')]

        if not student_details_files or not attendance_files:
            raise ValueError(f"No CSV files found for {subject_code}")

        # Loop through each csv file and read it using pandas
        dfs = []
        for csv_file in student_details_files + attendance_files:
            try:
                df = pd.read_csv(csv_file)
                dfs.append(df)
            except pd.errors.EmptyDataError:
                print(f"Warning: Empty CSV file {csv_file}, skipping")
                continue

        if not dfs:
            raise ValueError(f"No valid data found in CSV files for {subject_code}")

        # Concatenate the list of dataframes into a single dataframe
        combined_df = pd.concat(dfs, ignore_index=True)

        # Get unique enrollments from attendance files (not student details)
        attendance_df = pd.concat([pd.read_csv(f) for f in attendance_files if os.path.exists(f)], ignore_index=True)
        unique_enrollments = attendance_df['Enrollment'].unique()

        # Take user input for the total number of classes that have occurred
        total_classes = int(request.form['total_classes'])

        # Get database connection
        conn = get_connection()

        # Process each unique enrollment
        results = []
        for enrollment in unique_enrollments:
            student_attendance = attendance_df[attendance_df['Enrollment'] == enrollment]
            attended_count = len(student_attendance)

            # Get student name from student details
            student_info = combined_df[combined_df['Enrollment'] == enrollment]
            if not student_info.empty:
                name = student_info['Name'].iloc[0]
            else:
                name = "Unknown"

            percentage = round((attended_count / total_classes) * 100, 2)

            # Insert attendance records
            for _, row in student_attendance.iterrows():
                try:
                    cur = conn.cursor()
                    try:
                        if hasattr(conn, 'get_server_info'):  # MySQL
                            cur.execute("""
                                INSERT INTO attendance_records (enrollment, name, subject_code, date, time)
                                VALUES (%s, %s, %s, %s, %s)
                                ON DUPLICATE KEY UPDATE name=VALUES(name)
                            """, (
                                str(row['Enrollment']),
                                str(row['Name']),
                                subject_code,
                                str(row['Date']),
                                str(row['Time'])
                            ))
                        else:  # SQLite
                            cur.execute("""
                                INSERT OR REPLACE INTO attendance_records (enrollment, name, subject_code, date, time)
                                VALUES (?, ?, ?, ?, ?)
                            """, (
                                str(row['Enrollment']),
                                str(row['Name']),
                                subject_code,
                                str(row['Date']),
                                str(row['Time'])
                            ))
                    finally:
                        cur.close()
                except Exception as e:
                    print(f"Error inserting attendance record: {e}")

            # Insert or update summary
            try:
                cur = conn.cursor()
                try:
                    if hasattr(conn, 'get_server_info'):  # MySQL
                        cur.execute("""
                            INSERT INTO attendance_summaries (enrollment, name, subject_code, attended_classes, total_classes, percentage)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON DUPLICATE KEY UPDATE
                            attended_classes=VALUES(attended_classes),
                            total_classes=VALUES(total_classes),
                            percentage=VALUES(percentage)
                        """, (
                            str(enrollment),
                            str(name),
                            subject_code,
                            attended_count,
                            total_classes,
                            percentage
                        ))
                    else:  # SQLite
                        cur.execute("""
                            INSERT OR REPLACE INTO attendance_summaries (enrollment, name, subject_code, attended_classes, total_classes, percentage)
                            VALUES (?, ?, ?, ?, ?, ?)
                        """, (
                            str(enrollment),
                            str(name),
                            subject_code,
                            attended_count,
                            total_classes,
                            percentage
                        ))
                finally:
                    cur.close()
            except Exception as e:
                print(f"Error inserting attendance summary: {e}")

            results.append({
                'Enrollment': enrollment,
                'Name': name,
                'Count': attended_count,
                'Total Classes': total_classes,
                'Percentage': percentage
            })

        conn.commit()
        conn.close()

        # Return results as DataFrame for compatibility
        result_df = pd.DataFrame(results)
        return result_df

    except Exception as e:
        print(f"Error processing attendance for {subject_code}: {e}")
        raise


############################## SUBJECT ROUTES ################################
@app.route('/nosql', methods=['POST'])
def nosql():
    try:
        output_file = process_subject_attendance('nosql')
        return redirect('/table')
    except Exception as e:
        flash(f'Error processing NOSQL attendance: {str(e)}', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/table')
def display_table():
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                SELECT enrollment, name, attended_classes as Count, total_classes as 'Total Classes', percentage as Percentage
                FROM attendance_summaries
                WHERE subject_code = 'nosql'
                ORDER BY enrollment
            """)
            results = cursor.fetchall()
        finally:
            cursor.close()
        conn.close()

        if not results:
            flash('No NOSQL attendance data found. Please process attendance first.', 'error')
            return redirect(url_for('studentattendance'))

        df = pd.DataFrame(results)
        return render_template('table.html', data=df.to_html(index=False))
    except Exception as e:
        print(f"Error fetching NOSQL attendance: {e}")
        flash('Error loading attendance data.', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/data_science', methods=['POST'])
def data_science():
    try:
        output_file = process_subject_attendance('data_science')
        return redirect('/table1')
    except Exception as e:
        flash(f'Error processing DATA SCIENCE attendance: {str(e)}', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/table1')
def display_table1():
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                SELECT enrollment, name, attended_classes as Count, total_classes as 'Total Classes', percentage as Percentage
                FROM attendance_summaries
                WHERE subject_code = 'data_science'
                ORDER BY enrollment
            """)
            results = cursor.fetchall()
        finally:
            cursor.close()
        conn.close()

        if not results:
            flash('No DATA SCIENCE attendance data found. Please process attendance first.', 'error')
            return redirect(url_for('studentattendance'))

        df = pd.DataFrame(results)
        return render_template('table.html', data=df.to_html(index=False))
    except Exception as e:
        print(f"Error fetching DATA SCIENCE attendance: {e}")
        flash('Error loading attendance data.', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/artificial_intelligence', methods=['POST'])
def artificial_intelligence():
    try:
        output_file = process_subject_attendance('artificial_intelligence')
        return redirect('/table2')
    except Exception as e:
        flash(f'Error processing ARTIFICIAL INTELLIGENCE attendance: {str(e)}', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/table2')
def display_table2():
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                SELECT enrollment, name, attended_classes as Count, total_classes as 'Total Classes', percentage as Percentage
                FROM attendance_summaries
                WHERE subject_code = 'artificial_intelligence'
                ORDER BY enrollment
            """)
            results = cursor.fetchall()
        finally:
            cursor.close()
        conn.close()

        if not results:
            flash('No ARTIFICIAL INTELLIGENCE attendance data found. Please process attendance first.', 'error')
            return redirect(url_for('studentattendance'))

        df = pd.DataFrame(results)
        return render_template('table.html', data=df.to_html(index=False))
    except Exception as e:
        print(f"Error fetching ARTIFICIAL INTELLIGENCE attendance: {e}")
        flash('Error loading attendance data.', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/machine_learning', methods=['POST'])
def machine_learning():
    try:
        output_file = process_subject_attendance('machine_learning')
        return redirect('/table3')
    except Exception as e:
        flash(f'Error processing MACHINE LEARNING attendance: {str(e)}', 'error')
        return redirect(url_for('studentattendance'))


@app.route('/table3')
def display_table3():
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                SELECT enrollment, name, attended_classes as Count, total_classes as 'Total Classes', percentage as Percentage
                FROM attendance_summaries
                WHERE subject_code = 'machine_learning'
                ORDER BY enrollment
            """)
            results = cursor.fetchall()
        finally:
            cursor.close()
        conn.close()

        if not results:
            flash('No MACHINE LEARNING attendance data found. Please process attendance first.', 'error')
            return redirect(url_for('studentattendance'))

        df = pd.DataFrame(results)
        return render_template('table.html', data=df.to_html(index=False))
    except Exception as e:
        print(f"Error fetching MACHINE LEARNING attendance: {e}")
        flash('Error loading attendance data.', 'error')
        return redirect(url_for('studentattendance'))


############################## OVERALL ATTENDANCE ################################
@app.route('/overall_attendance')
def overall_attendance():
    try:
        overall_dir = os.path.join(BASE_DIR, "Attendance_management", "Attendance", "overall")
        os.makedirs(overall_dir, exist_ok=True)
        overall_csv = os.path.join(overall_dir, "overall_attendance.csv")

        # Gather all attendance CSVs from subjects
        attendance_root = os.path.join(BASE_DIR, "Attendance_management", "Attendance")
        subject_dirs = [d for d in os.listdir(attendance_root) 
                        if os.path.isdir(os.path.join(attendance_root, d)) and d != "overall"]

        all_records = []
        for subject in subject_dirs:
            subject_dir = os.path.join(attendance_root, subject)
            for f in os.listdir(subject_dir):
                if f.endswith(".csv"):
                    try:
                        df = pd.read_csv(os.path.join(subject_dir, f))
                        df["Subject"] = subject
                        all_records.append(df)
                    except Exception as e:
                        print(f"Skipping {f}: {e}")

        if not all_records:
            flash("No attendance data found in subject CSVs.", "error")
            return redirect(url_for("studentattendance"))

        combined_df = pd.concat(all_records, ignore_index=True)

        # Count total conducted classes (unique subject-date combos)
        combined_df["Date"] = pd.to_datetime(combined_df["Date"])
        total_classes = combined_df.groupby(["Subject", "Date"]).ngroup().nunique()

        # Count attendance per student
        summary = combined_df.groupby(["Enrollment", "Name"]).size().reset_index(name="Attended")
        summary["Total Classes"] = total_classes
        summary["Percentage"] = (summary["Attended"] / total_classes * 100).round(2)

        # Save single CSV for both overall + visualization
        summary.to_csv(overall_csv, index=False)
        print(f"Overall attendance saved to {overall_csv}")

        flash("Overall attendance calculated successfully!", "success")
        return redirect("/table4")

    except Exception as e:
        print(f"Error calculating overall attendance: {e}")
        flash("Error calculating overall attendance.", "error")
        return redirect(url_for("studentattendance"))


@app.route('/table4')
def display_table4():
    try:
        overall_csv = os.path.join(BASE_DIR, "Attendance_management", "Attendance", "overall", "overall_attendance.csv")

        if not os.path.exists(overall_csv):
            flash("No overall attendance CSV found. Please calculate overall attendance first.", "error")
            return redirect(url_for("studentattendance"))

        df = pd.read_csv(overall_csv)

        if df.empty:
            flash("Overall attendance CSV is empty.", "error")
            return redirect(url_for("studentattendance"))

        return render_template("table.html", data=df.to_html(index=False))

    except Exception as e:
        print(f"Error fetching overall attendance: {e}")
        flash("Error loading overall attendance data.", "error")
        return redirect(url_for("studentattendance"))


@app.route('/visualize')
def visualize():
    try:
        overall_csv = os.path.join(BASE_DIR, "Attendance_management", "Attendance", "overall", "overall_attendance.csv")

        if not os.path.exists(overall_csv):
            flash("No overall attendance CSV found. Please calculate overall attendance first.", "error")
            return redirect(url_for("studentattendance"))

        data = pd.read_csv(overall_csv)

        if data.empty:
            flash("Overall attendance CSV is empty.", "error")
            return redirect(url_for("studentattendance"))

        # Define filter conditions and plot titles
        filters = {
            'above_90': {'title': 'Attendance Above 90%', 'condition': data['Percentage'] > 90},
            'below_50': {'title': 'Attendance Below 50%', 'condition': data['Percentage'] <= 50},
            'below_30': {'title': 'Attendance Below 30%', 'condition': data['Percentage'] < 30},
            'mid_range': {'title': 'Attendance Between 60% and 80%', 'condition': (data['Percentage'] >= 60) & (data['Percentage'] <= 80)}
        }

        plots = {}
        for key, value in filters.items():
            filtered_data = data[value['condition']]
            fig, ax = plt.subplots()
            ax.bar(filtered_data['Name'], filtered_data['Percentage'])
            ax.set_xlabel('Name')
            ax.set_ylabel('Attendance Percentage')
            ax.set_title(value['title'])

            from io import BytesIO
            buffer = BytesIO()
            fig.savefig(buffer, format='png')
            buffer.seek(0)
            graph = base64.b64encode(buffer.getvalue()).decode('utf-8')
            plots[key] = graph
            plt.close(fig)

        return render_template("visualize.html", plots=plots)

    except Exception as e:
        print(f"Error in visualize route: {e}")
        flash("Error generating visualizations.", "error")
        return redirect(url_for("studentattendance"))


############################## SEND MAIL TO STUDENT WHOSE ATTENDANCE IS BELOW 75% ################################
def read_csv(file_path):
    data = []
    with open(file_path, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            data.append(row)
    return data


def send_email(to_email, name):
    """Send attendance alert email to student."""
    from_email = os.getenv('EMAIL_USER', '[Your_Email]')
    password = os.getenv('EMAIL_PASSWORD', '[Your_Generated_Key]')

    if from_email == '[Your_Email]' or password == '[Your_Generated_Key]':
        print("Email credentials not configured. Please set EMAIL_USER and EMAIL_PASSWORD environment variables.")
        return False

    subject = 'Low Attendance Alert'
    message = f"Dear {name},\n\nYour attendance percentage is below 75%.\n\nPlease make sure to attend all classes.\n\nThanks & Regards,\nAPSIT"

    msg = MIMEMultipart()
    msg['From'] = from_email
    msg['To'] = to_email
    msg['Subject'] = subject
    msg.attach(MIMEText(message))

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(from_email, password)
        server.sendmail(from_email, to_email, msg.as_string())
        print(f"Email sent successfully to {to_email}")
        return True
    except Exception as e:
        print(f"Error sending email to {to_email}: {e}")
        return False


def send_email1(to_parent_email):
    """Send attendance alert email to parent."""
    from_email = os.getenv('EMAIL_USER', '[Your_Email]')
    password = os.getenv('EMAIL_PASSWORD', '[Your_Generated_Key]')

    if from_email == '[Your_Email]' or password == '[Your_Generated_Key]':
        print("Email credentials not configured. Please set EMAIL_USER and EMAIL_PASSWORD environment variables.")
        return False

    subject = 'Low Attendance Alert'
    message = f"Dear Parent,\n\nYour ward's attendance percentage is below 75%.\n\nPlease ensure that your ward attends all classes.\n\nThanks & Regards,\nAPSIT"

    msg = MIMEMultipart()
    msg['From'] = from_email
    msg['To'] = to_parent_email
    msg['Subject'] = subject
    msg.attach(MIMEText(message))

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(from_email, password)
        server.sendmail(from_email, to_parent_email, msg.as_string())
        print(f"Email sent successfully to parent at {to_parent_email}")
        return True
    except Exception as e:
        print(f"Error sending email to parent at {to_parent_email}: {e}")
        return False

# route to check attendance and send email to students and parents


@app.route('/send_mail')
def send_mail():
    """Send attendance alert emails to students and parents with attendance below 75%."""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            # Get overall attendance data
            cursor.execute("""
                SELECT enrollment, name, percentage
                FROM attendance_summaries
                WHERE subject_code = 'overall' AND percentage < 75
                ORDER BY enrollment
            """)
            attendance_data = cursor.fetchall()

            # Get student contact info
            cursor.execute("""
                SELECT enrollment, name, email, parent_email
                FROM student_info
                ORDER BY enrollment
            """)
            student_data = cursor.fetchall()
        finally:
            cursor.close()
        conn.close()

        if not attendance_data:
            flash('No students with attendance below 75% found.', 'info')
            return render_template('Email_send.html', students=[])

        if not student_data:
            flash('No student contact information available.', 'error')
            return redirect(url_for('studentattendance'))

        # Create lookup dict for student info
        student_lookup = {str(row['enrollment']): row for row in student_data}

        sent_students = []  # keep track of students to whom emails have been sent
        failed_emails = []  # keep track of failed email attempts

        for attendance_row in attendance_data:
            enrollment = str(attendance_row['enrollment'])
            name = attendance_row['name']
            percentage = attendance_row['percentage']

            if enrollment in student_lookup:
                student_info = student_lookup[enrollment]
                to_email = student_info['email']
                to_parent_email = student_info['parent_email']

                # Send emails and track results
                student_email_sent = send_email(to_email, name)
                parent_email_sent = send_email1(to_parent_email)

                if student_email_sent or parent_email_sent:
                    sent_students.append(name)
                else:
                    failed_emails.append(f"{name} ({to_email})")
            else:
                print(f"No contact info found for enrollment {enrollment}")

        # Provide feedback to user
        if sent_students:
            flash(f'Successfully sent attendance alerts to {len(sent_students)} students.', 'success')
        if failed_emails:
            flash(f'Failed to send emails to: {", ".join(failed_emails)}', 'warning')

        return render_template('Email_send.html', students=sent_students)

    except Exception as e:
        print(f"Error in send_mail route: {e}")
        flash('An error occurred while sending emails.', 'error')
        return redirect(url_for('studentattendance'))


############################## LAUNCH TKINTER APP ################################
# The face recognition functions are now implemented in main.py (Tkinter GUI)
# Users should launch the main.py GUI for face recognition tasks


@app.route('/manual_attendance', methods=['GET', 'POST'])
def manual_attendance():
    """Handle manual attendance by opening the subject CSV file."""
    if request.method == 'POST':
        try:
            subject = request.form.get('subject')

            if not subject:
                flash('Please select a subject.', 'error')
                return redirect(url_for('manual_attendance'))

            attendance_dir = os.path.join(BASE_DIR, "Attendance_management", "Attendance", subject)

            if not os.path.exists(attendance_dir):
                flash('No attendance data found for this subject.', 'error')
                return redirect(url_for('manual_attendance'))

            csv_files = [f for f in os.listdir(attendance_dir) if f.endswith('.csv')]

            if not csv_files:
                flash('No CSV files found for this subject.', 'error')
                return redirect(url_for('manual_attendance'))

            # Get the latest CSV file based on modification time
            latest_csv = max(csv_files, key=lambda f: os.path.getmtime(os.path.join(attendance_dir, f)))
            csv_path = os.path.join(attendance_dir, latest_csv)

            # Send the file for download
            return send_file(csv_path, as_attachment=True, download_name=f'{subject}_attendance.csv')

        except Exception as e:
            print(f"Error in manual attendance: {str(e)}")
            flash(f'Error opening attendance file: {str(e)}', 'error')
            return redirect(url_for('admin_dashboard'))
    else:
        return render_template('manual_attendance.html')


@app.route('/test_db_connection', methods=['GET'])
def test_db_connection():
    """Test database connection and return JSON response."""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('SELECT 1')
        finally:
            cursor.close()
        conn.close()

        return {'success': True, 'message': 'Database connection successful!'}

    except Exception as e:
        print(f"Database connection error: {e}")
        return {'success': False, 'message': f'Database connection failed: {str(e)}'}


if __name__ == '__main__':
    app.run(debug=True)
