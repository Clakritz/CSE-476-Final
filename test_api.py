#!/usr/bin/env python3
"""
Simple script to test if the API is accessible.
Run this while connected to ASU VPN to verify connectivity.
"""

import requests
import time

API_KEY = "cse476"
API_BASE = "http://10.4.58.53:41701/v1"
MODEL = "bens_model"


def test_api():
    print("Testing API connectivity...")
    print(f"API Base: {API_BASE}")
    print(f"Model: {MODEL}")
    print("-" * 40)

    url = f"{API_BASE}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2 + 2? Answer with just the number."}
        ],
        "temperature": 0.0,
        "max_tokens": 32,
    }

    try:
        print("Sending request...")
        start = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        elapsed = time.time() - start

        print(f"Status Code: {resp.status_code}")
        print(f"Response Time: {elapsed:.2f}s")

        if resp.status_code == 200:
            data = resp.json()
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            print(f"Model Response: {text}")
            print("-" * 40)
            print("SUCCESS! API is working.")
            return True
        else:
            print(f"Error Response: {resp.text}")
            print("-" * 40)
            print("FAILED! API returned an error.")
            return False

    except requests.exceptions.Timeout:
        print("ERROR: Request timed out after 30 seconds")
        print("-" * 40)
        print("FAILED! Cannot reach API. Are you connected to ASU VPN?")
        return False

    except requests.exceptions.ConnectionError as e:
        print(f"ERROR: Connection failed - {e}")
        print("-" * 40)
        print("FAILED! Cannot reach API. Are you connected to ASU VPN?")
        return False

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        print("-" * 40)
        print("FAILED! Unexpected error.")
        return False


if __name__ == "__main__":
    test_api()
