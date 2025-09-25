#!/usr/bin/env python3
"""
Script to clear all attendance records from database.
"""
import os
from config import get_db_connection

def clear_attendance_data():
    try:
        conn, error = get_db_connection()
        if conn is None:
            print(f'❌ Database connection failed: {error}')
            return False

        cursor = conn.cursor()

        # Delete all attendance records and summaries
        cursor.execute('DELETE FROM attendance_records')
        cursor.execute('DELETE FROM attendance_summaries')

        conn.commit()
        cursor.close()
        conn.close()

        print('✅ Successfully cleared all attendance records from database!')
        print('🧹 Database tables emptied: attendance_records, attendance_summaries')

    except Exception as e:
        print(f'❌ Error clearing database: {e}')
        import traceback
        traceback.print_exc()
        return False

    return True

if __name__ == '__main__':
    clear_attendance_data()
