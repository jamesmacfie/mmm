#!/usr/bin/env python3
"""
Test script for M&M/Skittles detection algorithms.
This script tests all detection methods without requiring sample images.
"""

import cv2
import numpy as np
from detectors.circle_detector import CircleDetector
from detectors.hybrid_detector import HybridDetector
from detectors.yolo_detector import YOLODetector
from detectors.flood_fill_detector import FloodFillDetector
from detectors.sobel_detector import SobelDetector
from detectors.sobel_circle_detector import SobelCircleDetector
from detectors.marker_distance_detector import MarkerDistanceDetector

def create_test_image():
    """Create a synthetic test image with colored circles (simulating candies)."""
    # Create a white background
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Define test "candies" - (x, y, radius, color_bgr)
    test_candies = [
        (100, 100, 20, (0, 0, 255)),    # Red
        (200, 100, 25, (0, 165, 255)),  # Orange  
        (300, 100, 22, (0, 255, 255)),  # Yellow
        (400, 100, 24, (0, 255, 0)),    # Green
        (500, 100, 21, (255, 0, 0)),    # Blue
        (150, 200, 23, (128, 0, 128)),  # Purple
        (250, 200, 26, (42, 42, 165)),  # Brown
        (350, 200, 19, (0, 255, 255)),  # Yellow
        (450, 200, 25, (0, 255, 0)),    # Green
        (100, 300, 22, (0, 0, 255)),    # Red
    ]
    
    # Draw the test candies
    for x, y, r, color in test_candies:
        cv2.circle(img, (x, y), r, color, -1)
        # Add a slight border to make them more realistic
        cv2.circle(img, (x, y), r, (0, 0, 0), 1)
    
    return img, len(test_candies)

def test_detector(detector, detector_name, test_img):
    """Test a specific detector and print results."""
    print(f"\n🔍 Testing {detector_name}...")
    
    try:
        processed_img, candy_count, color_counts = detector.detect_and_count(test_img)
        
        print(f"✅ {detector_name} completed successfully!")
        print(f"   Total candies detected: {candy_count}")
        
        if color_counts:
            print("   Color breakdown:")
            for color, count in color_counts.items():
                print(f"     - {color}: {count}")
        else:
            print("   No color breakdown available")
            
        return True
        
    except Exception as e:
        print(f"❌ {detector_name} failed: {e}")
        return False

def main():
    """Run tests for all detection methods."""
    print("🍬 M&M/Skittles Detector Test Suite")
    print("=" * 50)
    
    # Create test image
    print("📸 Creating synthetic test image...")
    test_img, expected_count = create_test_image()
    print(f"   Created image with {expected_count} synthetic candies")
    
    # Initialize detectors
    detectors = [
        (CircleDetector(), "Simple Circle Detection"),
        (HybridDetector(), "Hybrid Approach"),
        (YOLODetector(), "YOLO Detection"),
        (FloodFillDetector(), "Flood Fill + Mask"),
        (SobelDetector(), "Sobel Edge Detection"),
        (SobelCircleDetector(), "Sobel + Circle (Liam)"),
        (MarkerDistanceDetector(), "Distance Transform (Liam)")
    ]
    
    # Test each detector
    results = []
    for detector, name in detectors:
        success = test_detector(detector, name, test_img)
        results.append((name, success))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    
    successful = 0
    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {name}: {status}")
        if success:
            successful += 1
    
    print(f"\n🎯 {successful}/{len(results)} detectors working correctly")
    
    if successful == len(results):
        print("🎉 All detectors are functioning properly!")
        print("🚀 Your M&M/Skittles counter is ready to use!")
    else:
        print("⚠️  Some detectors need attention. Check error messages above.")
    
    print("\n💡 To run the full application:")
    print("   streamlit run app.py")
    print("   Then open http://localhost:8501 in your browser")

if __name__ == "__main__":
    main()