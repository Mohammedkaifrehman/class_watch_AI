#!/usr/bin/env python3
import sys
sys.path.append('.')
from db import get_connection

def check_visualization_data():
    """Check current students in overall visualization"""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute('SELECT DISTINCT enrollment, name FROM attendance_summaries WHERE subject_code = "overall" ORDER BY enrollment')
        results = cursor.fetchall()
        print('Current students in overall visualization:')
        for row in results:
            if hasattr(conn, 'get_server_info'):  # MySQL
                enrollment = row['enrollment']
                name = row['name']
            else:  # SQLite
                enrollment = row[0]
                name = row[1]
            print(f'Enrollment: {enrollment}, Name: {name}')
        return len(results)
    finally:
        cursor.close()
        conn.close()

if __name__ == "__main__":
    count = check_visualization_data()
    print(f"\nTotal students in visualization: {count}")
