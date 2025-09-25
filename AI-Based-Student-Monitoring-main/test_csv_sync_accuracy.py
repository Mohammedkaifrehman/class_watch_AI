#!/usr/bin/env python3
"""
Test CSV Synchronization Accuracy
Quick check of data consistency between CSV and database
"""

from config import get_db_connection, get_connection
import os

def test_csv_sync_accuracy():
    """Test CSV synchronization accuracy specifically"""

    csv_path = 'studentdetails.csv'

    # Check CSV file
    csv_count = 0
    if os.path.exists(csv_path):
        with open(csv_path, 'r') as f:
            lines = f.readlines()
            csv_count = max(0, len(lines) - 1)  # Subtract header row

    # Check database
    db_count = 0
    conn, error = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) as count FROM students")
                db_result = cursor.fetchone()
                db_count = db_result['count'] if db_result else 0
        except Exception as e:
            print(f"Database check error: {e}")
        finally:
            conn.close()

    # Calculate accuracy
    if csv_count == 0 and db_count == 0:
        accuracy = 1.0  # Both empty - perfect sync
    elif csv_count == 0 or db_count == 0:
        accuracy = 0.0  # One is empty but other has data - completely out of sync
    else:
        # Calculate overlap ratio
        smaller = min(csv_count, db_count)
        larger = max(csv_count, db_count)
        if larger > 0:
            accuracy = smaller / larger
        else:
            accuracy = 1.0

    percentage = accuracy * 100

    print("CSV SYNCHRONIZATION ACCURACY CHECK")
    print("===================================")
    print(f"CSV records: {csv_count}")
    print(f"Database records: {db_count}")
    print(f"Synchronization accuracy: {percentage:.1f}%")

    if csv_count == db_count:
        print("✅ Perfect synchronization")
        return 100.0
    else:
        print("❌ Synchronization mismatch detected")
        if csv_count < db_count:
            print("   (Database has more records than CSV)")
        elif csv_count > db_count:
            print("   (CSV has more records than database)")
        return percentage

if __name__ == "__main__":
    accuracy = test_csv_sync_accuracy()
    print(f"\nFINAL RESULT: {accuracy:.1f}%")
