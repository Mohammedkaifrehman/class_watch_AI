#!/usr/bin/env python3
"""
Integration test script for AI-Based Student Monitoring System
Tests the integration between Flask web app and Tkinter desktop app
"""

import os
import sys
import subprocess
import time
from config import (
    BASE_DIR, STUDENT_DETAILS_CSV, get_db_connection,
    sync_csv_to_db, sync_db_to_csv, ensure_directories
)

def test_directories():
    """Test that all required directories exist"""
    print("=== TESTING DIRECTORIES ===")
    required_dirs = [
        'StudentDetails',
        'TrainingImages',
        'TrainingImageLabel',
        'Attendance_management/Attendance',
        'templates',
        'static'
    ]

    for dir_name in required_dirs:
        dir_path = os.path.join(BASE_DIR, dir_name)
        if os.path.exists(dir_path):
            print(f"✓ {dir_name}")
        else:
            print(f"✗ {dir_name} - MISSING")
            return False
    print("All directories exist ✓")
    return True

def test_csv_file():
    """Test that CSV file exists with proper headers"""
    print("\n=== TESTING CSV FILE ===")
    if os.path.exists(STUDENT_DETAILS_CSV):
        print(f"✓ CSV file exists: {STUDENT_DETAILS_CSV}")
        try:
            with open(STUDENT_DETAILS_CSV, 'r') as f:
                first_line = f.readline().strip()
                expected_headers = "Name,Enrollment,Email ID,Parent's Email,Contact Number"
                if first_line == expected_headers:
                    print("✓ CSV headers are correct")
                    return True
                else:
                    print(f"✗ CSV headers incorrect. Expected: {expected_headers}")
                    print(f"  Found: {first_line}")
                    return False
        except Exception as e:
            print(f"✗ Error reading CSV: {e}")
            return False
    else:
        print("✗ CSV file does not exist")
        return False

def test_database_connection():
    """Test database connection"""
    print("\n=== TESTING DATABASE CONNECTION ===")
    connection, error = get_db_connection()
    if connection is None:
        print(f"✗ Database connection failed: {error}")
        return False

    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 as test")
            result = cursor.fetchone()
            if result and result['test'] == 1:
                print("✓ Database connection successful")
                print("✓ Test query executed successfully")
                return True
            else:
                print("✗ Test query failed")
                return False
    except Exception as e:
        print(f"✗ Database query failed: {e}")
        return False
    finally:
        connection.close()

def test_flask_app():
    """Test Flask app can be imported and basic structure"""
    print("\n=== TESTING FLASK APP ===")
    try:
        # Test if Flask app can be imported
        import app
        print("✓ Flask app module imported successfully")

        # Test if app object exists
        if hasattr(app, 'app'):
            print("✓ Flask app object exists")
            return True
        else:
            print("✗ Flask app object not found")
            return False

    except Exception as e:
        print(f"✗ Flask app test failed: {e}")
        return False

def test_imports():
    """Test that all required modules can be imported"""
    print("\n=== TESTING IMPORTS ===")
    modules_to_test = [
        'config',
        'db',
        'flask',
        'tkinter',
        'cv2',
        'pandas',
        'numpy',
        'PIL'
    ]

    failed_imports = []
    for module in modules_to_test:
        try:
            if module == 'cv2':
                import cv2
            elif module == 'PIL':
                import PIL
            else:
                __import__(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module} - Import failed: {e}")
            failed_imports.append(module)

    if failed_imports:
        print(f"\n✗ Failed to import: {', '.join(failed_imports)}")
        return False
    else:
        print("All required modules imported successfully ✓")
        return True

def test_data_sync():
    """Test data synchronization between CSV and database"""
    print("\n=== TESTING DATA SYNCHRONIZATION ===")

    # Test CSV to DB sync
    try:
        sync_csv_to_db()
        print("✓ CSV to DB sync completed")
    except Exception as e:
        print(f"✗ CSV to DB sync failed: {e}")
        return False

    # Test DB to CSV sync
    try:
        sync_db_to_csv()
        print("✓ DB to CSV sync completed")
    except Exception as e:
        print(f"✗ DB to CSV sync failed: {e}")
        return False

    return True

def main():
    """Run all integration tests"""
    print("AI-BASED STUDENT MONITORING SYSTEM - INTEGRATION TEST")
    print("=" * 60)

    # Ensure directories exist
    ensure_directories()

    tests = [
        ("Directory Structure", test_directories),
        ("CSV File Format", test_csv_file),
        ("Module Imports", test_imports),
        ("Database Connection", test_database_connection),
        ("Data Synchronization", test_data_sync),
        ("Flask Application", test_flask_app),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"FAILED: {test_name}")
        except Exception as e:
            print(f"ERROR in {test_name}: {e}")

    print("\n" + "=" * 60)
    print(f"INTEGRATION TEST RESULTS: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 ALL TESTS PASSED! System is ready to run.")
        print("\nTo start the system:")
        print("1. Web Interface: python app.py")
        print("2. Desktop App: python main.py")
        return True
    else:
        print("❌ Some tests failed. Please fix the issues before running the system.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
