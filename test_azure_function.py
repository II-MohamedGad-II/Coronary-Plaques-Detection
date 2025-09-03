#!/usr/bin/env python3
"""
Local Test Script for Azure Function App
========================================

This script tests the Azure Function App locally before deployment.
It simulates the HTTP requests that will be made to the deployed API.
"""

import requests
import base64
import json
import os
import sys
from pathlib import Path

def test_health_endpoint(base_url):
    """Test the health check endpoint."""
    print("🔍 Testing health endpoint...")
    
    try:
        response = requests.get(f"{base_url}/api/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        
        if response.status_code == 200:
            print("✅ Health check passed!")
            return True
        else:
            print("❌ Health check failed!")
            return False
            
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_info_endpoint(base_url):
    """Test the API info endpoint."""
    print("\n🔍 Testing info endpoint...")
    
    try:
        response = requests.get(f"{base_url}/api/info")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            info = response.json()
            print(f"Service: {info['service']}")
            print(f"Version: {info['version']}")
            print(f"Accuracy: {info['accuracy']}")
            print("✅ Info endpoint working!")
            return True
        else:
            print("❌ Info endpoint failed!")
            return False
            
    except Exception as e:
        print(f"❌ Info endpoint error: {e}")
        return False

def test_detection_multipart(base_url, image_path):
    """Test plaque detection with multipart form data."""
    print(f"\n🔍 Testing detection endpoint (multipart) with {image_path}...")
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return False
    
    try:
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(f"{base_url}/api/detect_plaques", files=files)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            
            # Print key results
            info = result.get('processing_info', {})
            print(f"Soft plaques: {info.get('soft_plaques_detected', 'N/A')}")
            print(f"Calcified plaques: {info.get('calcified_plaques_detected', 'N/A')}")
            print(f"Total plaques: {info.get('total_plaques_detected', 'N/A')}")
            print(f"Risk level: {info.get('risk_assessment', 'N/A')}")
            
            quality = info.get('image_quality', {})
            print(f"Quality score: {quality.get('quality_score', 'N/A')}")
            
            # Check if result image is included
            if 'result_image' in result:
                print("✅ Result image included in response")
            
            print("✅ Detection (multipart) successful!")
            return True
        else:
            print(f"❌ Detection failed: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Detection error: {e}")
        return False

def test_detection_json(base_url, image_path):
    """Test plaque detection with JSON base64."""
    print(f"\n🔍 Testing detection endpoint (JSON base64) with {image_path}...")
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return False
    
    try:
        # Read and encode image
        with open(image_path, 'rb') as f:
            image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        # Prepare JSON payload
        payload = {
            "image": f"data:image/jpeg;base64,{image_base64}"
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(
            f"{base_url}/api/detect_plaques", 
            data=json.dumps(payload),
            headers=headers
        )
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            
            # Print key results
            info = result.get('processing_info', {})
            print(f"Soft plaques: {info.get('soft_plaques_detected', 'N/A')}")
            print(f"Calcified plaques: {info.get('calcified_plaques_detected', 'N/A')}")
            print(f"Total plaques: {info.get('total_plaques_detected', 'N/A')}")
            print(f"Risk level: {info.get('risk_assessment', 'N/A')}")
            
            print("✅ Detection (JSON) successful!")
            return True
        else:
            print(f"❌ Detection failed: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Detection error: {e}")
        return False

def main():
    """Main test function."""
    print("🚀 Azure Function App Local Testing")
    print("===================================")
    
    # Configuration
    base_url = "http://localhost:7071"
    test_image = "PrimaryImage.jpg"
    
    # Check if test image exists
    if not os.path.exists(test_image):
        print(f"⚠️  Test image '{test_image}' not found.")
        print("Using any available .jpg file in current directory...")
        
        # Find any jpg file
        jpg_files = list(Path('.').glob('*.jpg'))
        if jpg_files:
            test_image = str(jpg_files[0])
            print(f"Found: {test_image}")
        else:
            print("❌ No .jpg files found in current directory!")
            print("Please ensure you have a test image file.")
            return False
    
    print(f"Base URL: {base_url}")
    print(f"Test Image: {test_image}")
    print()
    
    # Run tests
    tests_passed = 0
    total_tests = 4
    
    if test_health_endpoint(base_url):
        tests_passed += 1
    
    if test_info_endpoint(base_url):
        tests_passed += 1
    
    if test_detection_multipart(base_url, test_image):
        tests_passed += 1
    
    if test_detection_json(base_url, test_image):
        tests_passed += 1
    
    # Results summary
    print(f"\n📊 Test Results: {tests_passed}/{total_tests} passed")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! Your Azure Function App is ready for deployment.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the Azure Function implementation.")
        return False

if __name__ == "__main__":
    print("💡 Instructions:")
    print("1. Start the Azure Function locally: func start")
    print("2. Run this test script: python test_azure_function.py")
    print("3. Check all endpoints are working properly")
    print()
    
    if len(sys.argv) > 1 and sys.argv[1] == "--help":
        print("Usage:")
        print("  python test_azure_function.py           # Run all tests")
        print("  python test_azure_function.py --help    # Show this help")
        sys.exit(0)
    
    success = main()
    sys.exit(0 if success else 1)
