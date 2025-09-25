"""
Database utilities - now uses shared configuration
"""
from config import get_db_connection, sync_csv_to_db, sync_db_to_csv

def get_connection():
    """Get database connection using shared config"""
    connection, error = get_db_connection()
    if connection is None:
        raise Exception(f"Database connection failed: {error}")
    return connection

def init_schema():
    """Ensure required tables exist and sync data"""
    try:
        conn = get_connection()
        with conn.cursor() as cur:
            # Student info table
            cur.execute(
                """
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
                """
            )
            # Rename column if it exists as moodle_id
            try:
                cur.execute("ALTER TABLE student_info CHANGE moodle_id enrollment VARCHAR(64) NOT NULL UNIQUE;")
            except:
                pass  # Column might not exist or already renamed

            # Attendance records table
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_records (
                  id INT NOT NULL AUTO_INCREMENT,
                  enrollment VARCHAR(64) NOT NULL,
                  name VARCHAR(255) NOT NULL,
                  subject_code VARCHAR(32) NOT NULL,
                  date DATE NOT NULL,
                  time TIME NOT NULL,
                  PRIMARY KEY (id),
                  INDEX idx_enrollment_subject (enrollment, subject_code),
                  INDEX idx_date (date)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
                """
            )

            # Modify subject_code column length if it exists with shorter length
            try:
                cur.execute("ALTER TABLE attendance_records MODIFY COLUMN subject_code VARCHAR(32) NOT NULL;")
            except:
                pass  # Column might not exist or already correct

            # Attendance summaries table
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_summaries (
                  id INT NOT NULL AUTO_INCREMENT,
                  enrollment VARCHAR(64) NOT NULL,
                  name VARCHAR(255) NOT NULL,
                  subject_code VARCHAR(32) NOT NULL,
                  attended_classes INT NOT NULL,
                  total_classes INT NOT NULL,
                  percentage DECIMAL(5,2) NOT NULL,
                  PRIMARY KEY (id),
                  UNIQUE KEY unique_enrollment_subject (enrollment, subject_code),
                  INDEX idx_subject (subject_code)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
                """
            )

            # Modify subject_code column length if it exists with shorter length
            try:
                cur.execute("ALTER TABLE attendance_summaries MODIFY COLUMN subject_code VARCHAR(32) NOT NULL;")
            except:
                pass  # Column might not exist or already correct

        conn.commit()
        conn.close()

        # Sync data between CSV and database
        sync_csv_to_db()

    except Exception as e:
        print(f"Schema initialization failed: {str(e)}")
        # Continue without database if connection fails
        pass
