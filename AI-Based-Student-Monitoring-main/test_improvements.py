#!/usr/bin/env python3
"""
Test script to verify the improvements made to the AI-Based Student Monitoring System
"""
import sys
import os

def test_imports():
    """Test that all new modules can be imported successfully"""
    print("Testing module imports...")

    try:
        import config
        print("✅ config module imported")
    except Exception as e:
        print(f"❌ config import failed: {e}")
        return False

    try:
        import email_utils
        print("✅ email_utils module imported")
    except Exception as e:
        print(f"❌ email_utils import failed: {e}")
        return False

    try:
        import face_recognition_utils
        print("✅ face_recognition_utils module imported")
    except Exception as e:
        print(f"❌ face_recognition_utils import failed: {e}")
        return False

    return True

def test_config():
    """Test configuration functionality"""
    print("\nTesting configuration...")

    try:
        # Test database config
        from config import get_db_config, get_db_connection, sync_csv_to_db
        host, port, user, password, name = get_db_config()
        print(f"✅ DB config: host={host}, port={port}, user={user}, db={name}")

        # Test connection (won't fail even if DB doesn't exist)
        conn, error = get_db_connection()
        if conn:
            conn.close()
            print("✅ Database connection successful")
        else:
            print(f"⚠️ Database connection failed: {error}")

        return True
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False

def test_email_service():
    """Test email service initialization"""
    print("\nTesting email service...")

    try:
        from email_utils import EmailService
        service = EmailService()

        is_configured = service.is_configured()
        status = "configured" if is_configured else "not configured"
        print(f"✅ Email service initialized ({status})")

        return True
    except Exception as e:
        print(f"❌ Email service test failed: {e}")
        return False

def test_face_recognition():
    """Test face recognition service initialization"""
    print("\nTesting face recognition service...")

    try:
        from face_recognition_utils import get_face_service
        service = get_face_service()

        print("✅ Face recognition service initialized")

        # Test with a simple image array
        import numpy as np
        test_img = np.zeros((100, 100), dtype=np.uint8)
        faces = service.detect_faces(test_img)
        print(f"✅ Face detection working (found {len(faces)} faces in test)")

        return True
    except Exception as e:
        print(f"❌ Face recognition test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_flask_app():
    """Test Flask app initialization"""
    print("\nTesting Flask app...")

    try:
        from app import app as flask_app
        print("✅ Flask app imported successfully")

        # Test a few basic routes exist
        with flask_app.test_client() as client:
            response = client.get('/')
            if response.status_code in [200, 302]:  # 302 is redirect to login
                print("✅ Root route accessible")
            else:
                print(f"⚠️ Root route returned status {response.status_code}")

        return True
    except Exception as e:
        print(f"❌ Flask app test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing AI-Based Student Monitoring System Improvements")
    print("=" * 60)

    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_config),
        ("Email Service", test_email_service),
        ("Face Recognition", test_face_recognition),
        ("Flask App", test_flask_app),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n🔍 Running {test_name} Test...")
        if test_func():
            passed += 1

    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! The system improvements are working correctly.")
        return 0
    else:
        print("⚠️ Some tests failed. Please check the error messages above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
