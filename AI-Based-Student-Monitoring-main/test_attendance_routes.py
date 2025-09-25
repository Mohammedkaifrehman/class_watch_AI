import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app

def test_route(client, method, path, data=None):
    print(f"\n=== Testing {method.upper()} {path} ===")

    try:
        if method.upper() == 'POST':
            response = client.post(path, data=data)
        else:
            response = client.get(path)

        print(f"Status: {response.status_code}")

        if response.status_code in [301, 302]:
            print("Redirected to:", response.headers.get('Location', 'unknown'))
        elif 'table' in path or 'visualize' in path:
            if '<table>' in response.get_data(as_text=True):
                print("✓ Contains table data - SUCCESS")
            elif 'plot' in response.get_data(as_text=True) or 'b64' in response.get_data(as_text=True):
                print("✓ Contains chart/plot data - SUCCESS")
            else:
                print("Response preview:", response.get_data(as_text=True)[:300])
        else:
            print("Response preview:", response.get_data(as_text=True)[:200])

        return response

    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    with app.test_client() as client:
        # Test subject attendance routes
        test_route(client, 'POST', '/nosql', {'total_classes': 10})
        test_route(client, 'GET', '/table')

        test_route(client, 'POST', '/data_science', {'total_classes': 10})
        test_route(client, 'GET', '/table1')

        test_route(client, 'POST', '/artificial_intelligence', {'total_classes': 10})
        test_route(client, 'GET', '/table2')

        test_route(client, 'POST', '/machine_learning', {'total_classes': 10})
        test_route(client, 'GET', '/table3')

        # Test overall attendance
        test_route(client, 'GET', '/overall_attendance')
        test_route(client, 'GET', '/table4')

        # Test visualization
        test_route(client, 'GET', '/visualize')
