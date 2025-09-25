#!/usr/bin/env python3
"""
Diagnose CSV Synchronization Issues
Check data consistency between CSV file and database
"""

import csv
import os
from config import get_db_connection, STUDENT_DETAILS_CSV, sync_db_to_csv, sync_csv_to_db
import pandas as pd

def diagnose_csv_sync_issue():
    """Diagnose CSV synchronization problems"""

    print("🔍 DIAGNOSING CSV SYNCHRONIZATION ISSUE")
    print("=" * 50)

    # Check CSV content
    print("1. Checking CSV file content...")
    csv_records = []
    if os.path.exists(STUDENT_DETAILS_CSV):
        try:
            df = pd.read_csv(STUDENT_DETAILS_CSV)
            csv_records = df.to_dict('records')
            print(f"   📄 CSV contains {len(csv_records)} records")
            for i, record in enumerate(csv_records[:5]):  # Show first 5
                print(f"      {i+1}. Enrollment: {record.get('Enrollment', 'N/A')}, Name: {record.get('Name', 'N/A')}")
            if len(csv_records) > 5:
                print(f"      ... and {len(csv_records) - 5} more records")
        except Exception as e:
            print(f"   ❌ Error reading CSV: {e}")
            return False
    else:
        print(f"   ❌ CSV file not found at {STUDENT_DETAILS_CSV}")
        return False

    # Check database content
    print("\n2. Checking database content...")
    db_records = []
    conn, error = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cursor:
                cursor.execute('SELECT enrollment, name, email, parent_email, contact_number FROM student_info')
                db_records = cursor.fetchall()

            print(f"   🗃️ Database contains {len(db_records)} records")
            for i, record in enumerate(db_records[:5]):  # Show first 5
                print(f"      {i+1}. Enrollment: {record['enrollment']}, Name: {record['name']}")
            if len(db_records) > 5:
                print(f"      ... and {len(db_records) - 5} more records")

            conn.close()
        except Exception as e:
            print(f"   ❌ Database query error: {e}")
            return False
    else:
        print(f"   ❌ Database connection error: {error}")
        return False

    # Analyze differences
    print("\n3. Analyzing data differences...")

    # Create lookup dictionaries
    csv_by_enrollment = {str(record.get('Enrollment', '')).strip(): record for record in csv_records
                        if record.get('Enrollment')}
    db_by_enrollment = {str(record['enrollment']).strip(): record for record in db_records}

    csv_enrollments = set(csv_by_enrollment.keys())
    db_enrollments = set(db_by_enrollment.keys())

    only_in_csv = csv_enrollments - db_enrollments
    only_in_db = db_enrollments - csv_enrollments
    in_both = csv_enrollments & db_enrollments

    print(f"   📊 Enrollments in CSV only: {len(only_in_csv)}")
    print(f"   📊 Enrollments in DB only: {len(only_in_db)}")
    print(f"   📊 Enrollments in both: {len(in_both)}")

    if only_in_csv:
        print("   Records only in CSV:")
        for enroll in only_in_csv:
            print(f"      - {enroll}: {csv_by_enrollment[enroll].get('Name', 'N/A')}")

    if only_in_db:
        print("   Records only in database:")
        for enroll in only_in_db:
            print(f"      - {enroll}: {db_by_enrollment[enroll]['name']}")

    # Check data consistency for common records
    if in_both:
        print("   🔍 Checking data consistency for common records...")
        mismatches = 0
        for enroll in in_both:
            csv_rec = csv_by_enrollment[enroll]
            db_rec = db_by_enrollment[enroll]

            csv_name = str(csv_rec.get('Name', '')).strip().lower()
            db_name = str(db_rec['name']).strip().lower()

            if csv_name != db_name:
                mismatches += 1
                print(f"      ❌ Name mismatch for {enroll}: CSV='{csv_rec.get('Name', 'N/A')}' DB='{db_rec['name']}'")

        if mismatches == 0:
            print("      ✅ All common records have matching names")

    # Test synchronization functions
    print("\n4. Testing synchronization functions...")

    print("   📤 Running sync_db_to_csv()...")
    try:
        sync_db_to_csv()
        print("      ✅ sync_db_to_csv completed")

        # Re-check CSV content
        if os.path.exists(STUDENT_DETAILS_CSV):
            df_after = pd.read_csv(STUDENT_DETAILS_CSV)
            csv_after = len(df_after)
            print(f"      📄 CSV after db_to_csv: {csv_after} records")

    except Exception as e:
        print(f"      ❌ sync_db_to_csv failed: {e}")

    print("   📥 Running sync_csv_to_db()...")
    try:
        sync_csv_to_db()
        print("      ✅ sync_csv_to_db completed")

        # Re-check database
        conn, error = get_db_connection()
        if conn:
            try:
                with conn.cursor() as cursor:
                    cursor.execute('SELECT COUNT(*) as count FROM student_info')
                    result = cursor.fetchone()
                    db_after = result['count']
                print(f"      🗃️ Database after csv_to_db: {db_after} records")
                conn.close()
            except Exception as e:
                print(f"      ❌ Database check failed: {e}")

    except Exception as e:
        print(f"      ❌ sync_csv_to_db failed: {e}")

    print("\n5. Recommendations:")
    if only_in_db and not only_in_csv:
        print("   💡 Database has more records than CSV. Run sync_db_to_csv() regularly.")
    elif only_in_csv and not only_in_db:
        print("   💡 CSV has more records than database. Run sync_csv_to_db() regularly.")
    elif len(in_both) == 0:
        print("   💡 No overlapping records. Complete data migration needed.")
    else:
        print("   💡 Data sync working but inconsistencies detected. Review CRUD operations.")

    return len(in_both) > 0  # Return True if there's some overlap

if __name__ == "__main__":
    success = diagnose_csv_sync_issue()

    if success:
        print("✅ Diagnosis completed")
    else:
        print("❌ Diagnosis failed")
