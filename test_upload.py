import requests

# Test the full upload flow like the browser does
test_file = "uploads/8a52bc9bc9ec43ac866d1570fdeb2519_IPL_2026_Mumbai_Indians_Rohit_Sharma_-_640x426.jpg"

print("Testing upload...")

with open(test_file, "rb") as f:
    files = {"file": ("test.jpg", f, "image/jpeg")}
    data = {"scale": "2"}

    try:
        response = requests.post(
            "http://localhost:5000/upload", files=files, data=data, timeout=60
        )
        result = response.json()

        print(f"Status: {response.status_code}")

        if result.get("success"):
            print(f"Output URL: {result['output_url']}")
            print(f"Detected: {result['detected_type']}")
            print(f"Confidence: {result['confidence']}")
            print(f"Output dims: {result['output_dims']}")

            # Try to download the output
            output_url = result["output_url"]
            print(f"\nTrying to download from: {output_url}")

            img_response = requests.get(
                f"http://localhost:5000{output_url}", timeout=30
            )
            print(f"Download status: {img_response.status_code}")
            print(f"Content length: {len(img_response.content)} bytes")

        else:
            print(f"Error: {result.get('error')}")

    except requests.exceptions.ConnectionError:
        print("Server not running!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
