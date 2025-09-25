"""
Shared configuration and utilities for AI-Based Student Monitoring System
"""
import os
import pymysql
import pandas as pd
import csv
from typing import Tuple, Optional

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory paths
STUDENT_DETAILS_DIR = os.path.join(BASE_DIR, 'StudentDetails')
TRAINING_IMAGES_DIR = os.path.join(BASE_DIR, 'TrainingImages')
TRAINING_LABEL_DIR = os.path.join(BASE_DIR, 'TrainingImageLabel')
ATTENDANCE_ROOT = os.path.join(BASE_DIR, 'Attendance_management', 'Attendance')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

# File paths
STUDENT_DETAILS_CSV = os.path.join(BASE_DIR, 'studentdetails.csv')
TRAINNER_YML = os.path.join(TRAINING_LABEL_DIR, 'trainer.yml')
HAAR_CASCADE_PATH = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')

# CSV Headers
STUDENT_CSV_HEADERS = ['Name', 'Enrollment', 'Email ID', "Parent's Email", 'Contact Number']
ATTENDANCE_CSV_HEADERS = ['Enrollment', 'Name', 'Date', 'Time']

# Database configuration
def get_db_config() -> Tuple[str, int, str, str, str]:
    """Get database configuration from environment variables or defaults"""
    host = os.environ.get('DB_HOST', 'localhost')
    port_str = os.environ.get('DB_PORT', '3306')
    try:
        port = int(port_str)
    except Exception:
        port = 3306
    user = os.environ.get('DB_USER', 'root')
    password = os.environ.get('DB_PASSWORD')
    name = os.environ.get('DB_NAME', 'ai_based_student_monitoring')
    return host, port, user, password, name

def get_db_connection():
    """Get database connection with error handling"""
    try:
        import pymysql
    except ImportError:
        return None, 'PyMySQL is not installed. Please install with: pip install PyMySQL'

    # Check if database is configured (if any DB env var is set)
    db_configured = any(key in os.environ for key in ['DB_HOST', 'DB_USER', 'DB_PASSWORD', 'DB_NAME'])

    if not db_configured:
        return None, 'Database not configured, running in CSV-only mode'

    host, port, user, password, name = get_db_config()
    if password is None:
        return None, 'Database password not set, running in CSV-only mode'

    try:
        connection = pymysql.connect(
            host=host,
            user=user,
            password=password,
            db=name,
            port=port,
            connect_timeout=5,
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )
        return connection, None
    except pymysql.Error as e:
        # Try to create database if it doesn't exist
        if e.args[0] == 1049:  # Unknown database
            try:
                temp_conn = pymysql.connect(
                    host=host, user=user, password=password, port=port,
                    connect_timeout=5, charset='utf8mb4'
                )
                with temp_conn.cursor() as cursor:
                    cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
                temp_conn.commit()
                temp_conn.close()

                # Try connecting again
                connection = pymysql.connect(
                    host=host, user=user, password=password, db=name, port=port,
                    connect_timeout=5, charset='utf8mb4', cursorclass=pymysql.cursors.DictCursor
                )
                return connection, None
            except Exception as create_err:
                return None, f'Failed to create database: {str(create_err)}'
        else:
            return None, f'Database connection failed: {str(e)}'
    except Exception as e:
        return None, f'Unexpected error: {str(e)}'

def ensure_directories():
    """Ensure all required directories exist"""
    directories = [
        STUDENT_DETAILS_DIR,
        TRAINING_IMAGES_DIR,
        TRAINING_LABEL_DIR,
        ATTENDANCE_ROOT,
        TEMPLATES_DIR,
        STATIC_DIR
    ]

    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            print(f"Created directory: {directory}")

def ensure_csv_files():
    """Ensure CSV files exist with proper headers"""
    # Student details CSV
    if not os.path.exists(STUDENT_DETAILS_CSV):
        with open(STUDENT_DETAILS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(STUDENT_CSV_HEADERS)
        print(f"Created student details CSV: {STUDENT_DETAILS_CSV}")

def sync_csv_to_db():
    """Sync CSV data to database"""
    if not os.path.exists(STUDENT_DETAILS_CSV):
        return

    connection, error = get_db_connection()
    if connection is None:
        print(f"Database sync failed: {error}")
        return

    try:
        with connection.cursor() as cursor:
            # Create table if not exists
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS student_info (
                    id INT NOT NULL AUTO_INCREMENT,
                    name VARCHAR(255) NOT NULL,
                    enrollment VARCHAR(64) NOT NULL UNIQUE,
                    email VARCHAR(255) NOT NULL,
                    parent_email VARCHAR(255) NOT NULL,
                    contact_number VARCHAR(32) NOT NULL,
                    PRIMARY KEY (id),
                    INDEX idx_enrollment (enrollment)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
            """)

            # Read CSV and sync to database
            df = pd.read_csv(STUDENT_DETAILS_CSV)
            for _, row in df.iterrows():
                cursor.execute("""
                    INSERT INTO student_info (name, enrollment, email, parent_email, contact_number)
                    VALUES (%s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                    name=VALUES(name), email=VALUES(email),
                    parent_email=VALUES(parent_email), contact_number=VALUES(contact_number)
                """, (
                    str(row['Name']).strip(),
                    str(row['Enrollment']).strip(),
                    str(row['Email ID']).strip() if pd.notna(row.get('Email ID')) else '',
                    str(row["Parent's Email"]).strip() if pd.notna(row.get("Parent's Email")) else '',
                    str(row['Contact Number']).strip() if pd.notna(row.get('Contact Number')) else ''
                ))

        connection.commit()
        print("CSV data synced to database successfully")

    except Exception as e:
        print(f"Error syncing CSV to database: {str(e)}")
    finally:
        connection.close()

def sync_db_to_csv():
    """Sync database data to CSV"""
    connection, error = get_db_connection()
    if connection is None:
        print(f"Database sync failed: {error}")
        return

    try:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT name, enrollment, email, parent_email, contact_number
                FROM student_info ORDER BY name
            """)
            results = cursor.fetchall()

            # Write to CSV
            with open(STUDENT_DETAILS_CSV, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(STUDENT_CSV_HEADERS)
                for row in results:
                    writer.writerow([
                        row['name'],
                        row['enrollment'],
                        row['email'],
                        row['parent_email'],
                        row['contact_number']
                    ])

        print("Database data synced to CSV successfully")

    except Exception as e:
        print(f"Error syncing database to CSV: {str(e)}")
    finally:
        connection.close()

def validate_student(enrollment: str, name: str) -> bool:
    """Validate if student exists in database"""
    connection, error = get_db_connection()
    if connection is None:
        return False

    try:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT COUNT(*) as count FROM student_info
                WHERE enrollment = %s AND LOWER(name) = LOWER(%s)
            """, (enrollment.strip(), name.strip()))

            result = cursor.fetchone()
            return result['count'] > 0
    except Exception:
        return False
    finally:
        connection.close()

def get_student_info(enrollment: str) -> Optional[dict]:
    """Get student information by enrollment"""
    connection, error = get_db_connection()
    if connection is None:
        return None

    try:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT * FROM student_info WHERE enrollment = %s
            """, (enrollment.strip(),))

            result = cursor.fetchone()
            return result
    except Exception:
        return None
    finally:
        connection.close()

# Initialize system
ensure_directories()
ensure_csv_files()
