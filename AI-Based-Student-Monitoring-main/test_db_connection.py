#!/usr/bin/env python3
"""
Test database connection for AI-Based Student Monitoring System
"""
import os
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("Environment variables loaded")
except Exception as e:
    print(f"Error loading dotenv: {e}")

from config import get_db_connection

print("Checking DB_PASSWORD in env:", os.environ.get('DB_PASSWORD'))
print("DB_PASSWORD in env:", 'DB_PASSWORD' in os.environ)

print("Testing database connection...")
connection, error = get_db_connection()

if connection is None:
    print(f"❌ Database connection failed: {error}")
else:
    print("✅ Database connection successful!")

    # Test a simple query
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        print("✅ Database query successful!")
    except Exception as e:
        print(f"❌ Database query failed: {str(e)}")
    finally:
        connection.close()
