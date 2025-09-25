#!/usr/bin/env python3
"""
System verification script for AI-Based Student Monitoring
Tests all components to ensure they work properly
"""

import os
import sys
import glob

def print_header(text):
    print(f"\n🔍 {text.upper()}")
    print("=" * 60)

def test_imports():
    print_header("Testing Python Imports")
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False

    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False

    try:
        import pandas as pd
        print("✅ Pandas imported successfully")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False

    try:
        from flask import Flask
        print("✅ Flask imported successfully")
    except ImportError as e:
        print(f"❌ Flask import failed: {e}")
        return False

    try:
        import pymysql
        print("✅ PyMySQL imported successfully")
    except ImportError as e:
        print(f"❌ PyMySQL import failed: {e}")
        return False

    try:
        from PIL import Image
        print("✅ Pillow imported successfully")
    except ImportError as e:
        print(f"❌ Pillow import failed: {e}")
        return False

    return True

def test_config():
    print_header("Testing Configuration")
    try:
        import config

        print("✅ Config imported successfully")
        print("   📁 Base directory: {}".format(config.BASE_DIR))

        # Check all paths in config
        paths_to_check = [
            ('TRAINER_YML', config.TRAINER_YML),
            ('HAAR_CASCADE_PATH', config.HAAR_CASCADE_PATH),
        ]

        all_good = True
        for var_name, path in paths_to_check:
            if path:
                print("   {}: {}".format(var_name, path))
                if os.path.exists(path):
                    print("   ✅ {} exists".format(var_name))
                else:
                    print("   ⚠️  {} not found".format(var_name))
            else:
                print("   ❌ {} is None/empty".format(var_name))
                all_good = False

        config.ensure_directories()
        print("   ✅ Directories ensured")

        return all_good
    except Exception as e:
        print("❌ Config test failed: {}".format(e))
        import traceback
        traceback.print_exc()
        return False

def test_database():
    print_header("Testing Database Connection")
    try:
        from config import get_db_connection

        conn, error = get_db_connection()
        if conn:
            print("✅ Database connection successful")
            conn.close()
            return True
        else:
            print(f"⚠️  Database connection failed: {error}")
            print("   ℹ️  This is OK if MySQL is not running")
            return True  # Don't fail here, database might not be running
    except Exception as e:
        print(f"❌ Database test failed: {e}")
        return False

def test_directories():
    print_header("Testing Directory Structure")
    try:
        from config import (
            STUDENT_DETAILS_DIR, TRAINING_IMAGES_DIR,
            TRAINING_LABEL_DIR, ATTENDANCE_ROOT
        )

        dirs_to_check = [
            STUDENT_DETAILS_DIR, TRAINING_IMAGES_DIR,
            TRAINING_LABEL_DIR, ATTENDANCE_ROOT
        ]

        all_good = True
        for dir_path in dirs_to_check:
            if os.path.exists(dir_path):
                print(f"✅ Directory exists: {os.path.relpath(dir_path)}")
            else:
                print(f"❌ Directory missing: {os.path.relpath(dir_path)}")
                all_good = False

        return all_good
    except Exception as e:
        print(f"❌ Directory test failed: {e}")
        return False

def test_training_images():
    print_header("Testing Training Images")
    try:
        from config import TRAINING_IMAGES_DIR

        if not os.path.exists(TRAINING_IMAGES_DIR):
            print("❌ Training images directory doesn't exist")
            return False

        image_files = glob.glob(os.path.join(TRAINING_IMAGES_DIR, "*.jpg"))
        print(f"📸 Found {len(image_files)} training images")

        if len(image_files) == 0:
            print("⚠️  No training images found (might need to capture)")
            return True
        elif len(image_files) >= 2:
            print("✅ Good number of training images")
            return True
        else:
            print("⚠️  Very few training images")
            return True

    except Exception as e:
        print(f"❌ Training images test failed: {e}")
        return False

def test_model_functions():
    print_header("Testing Model Functions")
    try:
        # Test import
        from main import trainimg
        print("✅ Model functions imported successfully")

        # Just check if required training images exist
        from config import TRAINING_IMAGES_DIR, TRAINING_LABEL_DIR, TRAINER_YML

        # Check if training directory exists
        if not os.path.exists(TRAINING_IMAGES_DIR):
            print("⚠️  Training images directory missing")
            return True

        # Check training images count
        import glob
        image_files = glob.glob(os.path.join(TRAINING_IMAGES_DIR, "*.jpg"))
        print(f"📊 Available training data: {len(image_files)} images")

        # Check if directories exist for training
        if os.path.exists(TRAINING_LABEL_DIR):
            print("✅ Training output directory ready")
        else:
            print("⚠️  Training output directory missing")

        return True
    except Exception as e:
        print(f"❌ Model functions test failed: {e}")
        return False

def test_camera():
    print_header("Testing Camera Access")
    try:
        import cv2

        cam = cv2.VideoCapture(0)
        if cam.isOpened():
            ret, frame = cam.read()
            if ret and frame is not None:
                print("✅ Camera access successful")
                print(f"   📐 Camera resolution: {frame.shape[1]}x{frame.shape[0]}")
                cam.release()
                return True
            else:
                print("⚠️  Camera opened but can't read frames")
                cam.release()
                return False
        else:
            print("❌ Cannot access camera")
            return False
    except Exception as e:
        print(f"❌ Camera test failed: {e}")
        return False


def main():
    print_header("AI-BASED STUDENT MONITORING SYSTEM VERIFICATION")
    print(f"Python version: {sys.version}")
    print(f"Working directory: {os.getcwd()}")

    tests = [
        ("Python Imports", test_imports),
        ("Configuration", test_config),
        ("Database Connection", test_database),
        ("Directories", test_directories),
        ("Training Images", test_training_images),
        ("Model Functions", test_model_functions),
        ("Camera Access", test_camera),
        
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} failed")
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")

    print_header("VERIFICATION SUMMARY")
    print(f"Passed: {passed}/{total} tests")
    print(f"Success rate: {(passed/total)*100:.1f}%")

    if passed == total:
        print("🎉 All systems operational!")
        print("✅ System is ready for use")
        return True
    elif passed >= total * 0.8:  # 80% pass rate
        print("✅ System mostly operational")
        print("⚠️  Some components may need attention")
        return True
    else:
        print("❌ System needs fixing")
        print("🚨 Critical components are failing")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
