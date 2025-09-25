import os
import pandas as pd

# Fix attendance CSV files with correct formats
def fix_csv_time_format(csv_path):
    """Convert time format from HH-MM-SS to HH:MM:SS"""
    try:
        if not os.path.exists(csv_path):
            print(f"File {csv_path} not found")
            return

        df = pd.read_csv(csv_path)
        print(f"Processing {csv_path}...")
        print(f"Original data:\n{df}")

        # Convert time format if needed
        if 'Time' in df.columns:
            df['Time'] = df['Time'].astype(str).str.replace('-', ':')

        # Ensure Date format is consistent
        if 'Date' in df.columns:
            df['Date'] = df['Date'].astype(str)

        df.to_csv(csv_path, index=False)
        print(f"Fixed file: {csv_path}")
        print(f"Updated data:\n{df}")

    except Exception as e:
        print(f"Error processing {csv_path}: {e}")

def ensure_subject_csv(subject):
    """Ensure subject CSV exists with proper headers"""
    subject_dir = f"Attendance_management/Attendance/{subject}"
    csv_path = f"{subject_dir}/{subject}.csv"

    os.makedirs(subject_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        # Create with correct headers
        df = pd.DataFrame(columns=['Enrollment', 'Name', 'Date', 'Time'])
        df.to_csv(csv_path, index=False)
        print(f"Created {csv_path}")

    # Add some test data
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        # Add sample data for kaif
        test_data = pd.DataFrame([
            {'Enrollment': 20100030, 'Name': 'kaif', 'Date': '2025-09-22', 'Time': '13:59:46'},
            {'Enrollment': 20100030, 'Name': 'kaif', 'Date': '2025-09-23', 'Time': '14:00:00'}
        ])
        test_data.to_csv(csv_path, index=False)
        print(f"Added test data to {csv_path}")

# Fix existing files
fix_csv_time_format('Attendance_management/Attendance/nosql/nosql.csv')
fix_csv_time_format('Attendance_management/Attendance/data_science/data_science.csv')

# Ensure all subject directories and CSV files exist with test data
subjects = ['nosql', 'data_science', 'artificial_intelligence', 'machine_learning']
for subject in subjects:
    ensure_subject_csv(subject)

print("All attendance CSV files processed.")
