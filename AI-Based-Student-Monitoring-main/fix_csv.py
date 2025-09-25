import csv
import os

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(script_dir, 'studentdetails.csv')

# Read current content
with open(csv_file, 'r') as f:
    lines = f.readlines()

# Fix the header
if lines:
    lines[0] = 'Name,Enrollment,Email ID,Parent\'s Email,Contact Number\n'
    print("Fixed CSV header")

# Write back
with open(csv_file, 'w') as f:
    f.writelines(lines)

print("CSV headers fixed successfully!")
