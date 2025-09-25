#!/usr/bin/env python3
"""
Script to clear all student and attendance data from the system
"""

import os
from config import (
    STUDENT_DETAILS_CSV,
    TRAINING_IMAGES_DIR,
    BASE_DIR,
    get_db_connection
)

def clear_database():
    """Clear all data from database tables"""
    print("🗑️  Clearing database tables...")
    conn, error = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cursor:
                cursor.execute('DELETE FROM student_info')
                cursor.execute('DELETE FROM attendance_records')
                cursor.execute('DELETE FROM attendance_summaries')
            conn.commit()
            conn.close()
            print("✅ Database cleared successfully")
            return True
        except Exception as e:
            print(f"❌ Error clearing database: {e}")
            return False
    else:
        print(f"❌ Database connection failed: {error}")
        return False

def clear_csv_files():
    """Clear CSV files"""
    print("🗑️  Clearing CSV files...")

    # Clear student details CSV
    if os.path.exists(STUDENT_DETAILS_CSV):
        try:
            import csv
            # Keep only the header row, clear all data rows
            with open(STUDENT_DETAILS_CSV, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Name', 'Enrollment', 'Email ID', "Parent's Email", 'Contact Number'])
            print("✅ StudentDetails.csv cleared (headers kept)")
        except Exception as e:
            print(f"❌ Error clearing CSV: {e}")
            return False
    else:
        print("⚠️  StudentDetails.csv not found")

    return True

def clear_training_images():
    """Remove all training images"""
    print("🗑️  Removing training images...")
    if os.path.exists(TRAINING_IMAGES_DIR):
        try:
            import glob
            # Remove all .jpg files in training images directory
            image_files = glob.glob(os.path.join(TRAINING_IMAGES_DIR, "*.jpg"))
            removed_count = 0
            for image_file in image_files:
                try:
                    os.remove(image_file)
                    removed_count += 1
                except Exception as e:
                    print(f"⚠️  Failed to remove {os.path.basename(image_file)}: {e}")

            print(f"✅ Removed {removed_count} training images")
            return True
        except Exception as e:
            print(f"❌ Error clearing training images: {e}")
            return False
    else:
        print("⚠️  Training images directory not found")
        return True

def main():
    print("=" * 60)
    print("🧹 AI-BASED STUDENT MONITORING DATA CLEARANCE")
    print("=" * 60)
    print("This will remove ALL student data, attendance records, and training images.")
    print("The system will be reset to a clean state with no existing data.")
    print("-" * 60)

    success_count = 0
    total_steps = 3

    if clear_database():
        success_count += 1

    if clear_csv_files():
        success_count += 1

    if clear_training_images():
        success_count += 1

    print("-" * 60)
    if success_count == total_steps:
        print("🎉 SYSTEM SUCCESSFULLY CLEARED!")
        print("✅ All student data removed from database")
        print("✅ CSV files reset with empty data")
        print("✅ All training images removed")
        print("✅ System is ready for fresh start")
    else:
        print(f"⚠️  Clearance completed with {success_count}/{total_steps} successful steps")

    print("=" * 60)

if __name__ == "__main__":
    main()
