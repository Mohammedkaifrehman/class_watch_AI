import csv
import os

# Test the validation function
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def validate_student_data(enrollment, name):
    app_csv_path = os.path.join(BASE_DIR, 'studentdetails.csv')
    
    if not os.path.exists(app_csv_path):
        return False, "Registration file not found. Please register students through the web interface first."
    
    try:
        # First pass: check for exact match
        with open(app_csv_path, 'r', newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # Check if both Moodle ID (enrollment) and Name match exactly
                if row['Moodle ID'] == enrollment and row['Name'] == name:
                    return True, "Student validated successfully"
        
        # Second pass: check individual fields for better error messages
        with open(app_csv_path, 'r', newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            enrollment_exists = False
            name_exists = False
            
            for row in reader:
                if row['Moodle ID'] == enrollment:
                    enrollment_exists = True
                if row['Name'] == name:
                    name_exists = True
            
            if enrollment_exists and not name_exists:
                return False, f"Enrollment {enrollment} exists but name doesn't match registered name"
            elif name_exists and not enrollment_exists:
                return False, f"Name '{name}' exists but enrollment doesn't match registered enrollment"
            else:
                return False, f"Student with enrollment {enrollment} and name '{name}' not found in registration system"
                
    except Exception as e:
        return False, f"Error reading registration file: {str(e)}"

# Test cases
print("Testing validation function:")
print("1. Valid combination (20100987, kaifa):", validate_student_data('20100987', 'kaifa'))
print("2. Invalid enrollment (99999, kaifa):", validate_student_data('99999', 'kaifa'))
print("3. Invalid name (20100987, wrongname):", validate_student_data('20100987', 'wrongname'))
print("4. Both invalid (99999, wrongname):", validate_student_data('99999', 'wrongname'))
