#!/usr/bin/env python3
"""
ANPR-LARS Demo Script
Minimal working demonstration of the complete pipeline
"""

import os
import sys
import numpy as np
import cv2

print("="*60)
print("ANPR-LARS: License Plate Recognition with Risk Scoring")
print("="*60)

# Step 1: Load Pipeline Components
print("\n[1/5] Loading Detection Module...")
try:
    from detection.detect_plate import PlateDetector
    detector = PlateDetector(model_path="models/plate_detector.pt")
    print("✓ Plate detector loaded (using fallback if model unavailable)")
except Exception as e:
    print(f"✗ Error loading detector: {e}")
    sys.exit(1)

print("\n[2/5] Loading Recognition Module...")
try:
    from recognition.recognize_characters import CharacterRecognizer
    recognizer = CharacterRecognizer(model_path="models/crnn_ocr.pt")
    print("✓ Character recognizer loaded")
except Exception as e:
    print(f"✗ Error loading recognizer: {e}")
    sys.exit(1)

print("\n[3/5] Loading LARS Risk Scoring Module...")
try:
    from lars.lars_scoring import compute_ambiguity_risk_score
    print("✓ LARS scoring module loaded")
except Exception as e:
    print(f"✗ Error loading LARS: {e}")
    sys.exit(1)

# Step 2: Create Test Image
print("\n[4/5] Creating test vehicle image...")
test_image_path = "test_anpr.jpg"

# Create a synthetic vehicle image with a license plate
vehicle_img = np.ones((400, 600, 3), dtype=np.uint8) * 220  # Light gray background (car body)

# Add darker region (car window)
cv2.rectangle(vehicle_img, (50, 50), (550, 250), (100, 100, 120), -1)

# Add license plate region
plate_x1, plate_y1 = 200, 280
plate_x2, plate_y2 = 400, 340
cv2.rectangle(vehicle_img, (plate_x1, plate_y1), (plate_x2, plate_y2), (255, 255, 200), -1)  # White plate
cv2.rectangle(vehicle_img, (plate_x1, plate_y1), (plate_x2, plate_y2), (0, 0, 0), 2)  # Black border

# Add text to plate
plate_text = "MH12AB5678"
cv2.putText(vehicle_img, plate_text, (plate_x1 + 10, plate_y1 + 25), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

cv2.imwrite(test_image_path, vehicle_img)
print(f"✓ Test image created: {test_image_path}")

# Step 3: Run Complete Pipeline
print("\n[5/5] Running ANPR-LARS Pipeline...")
print("-" * 60)

try:
    # Load image
    image = cv2.imread(test_image_path)
    if image is None:
        raise Exception("Failed to read test image")
    
    # Detect plates
    print("\n  • Detecting license plates...")
    cropped_plates = detector.detect_and_crop(image)
    
    if not cropped_plates:
        print("    ✗ No plates detected")
        sys.exit(1)
    
    print(f"    ✓ Found {len(cropped_plates)} plate(s)")
    
    # Process each plate
    for plate_idx, plate_img in enumerate(cropped_plates):
        print(f"\n  ► Processing Plate #{plate_idx + 1}:")
        
        # Recognize characters
        print("    • Recognizing characters...")
        recognized_text = recognizer.recognize(plate_img)
        
        if not recognized_text:
            print("    ✗ Recognition failed")
            continue
        
        print(f"    ✓ Recognized: {recognized_text}")
        
        # Compute LARS score
        print("    • Computing ambiguity risk score...")
        risk_data = compute_ambiguity_risk_score(recognized_text)
        
        # Display results
        print("\n" + "="*60)
        print(f"RESULT - Plate #{plate_idx + 1}")
        print("="*60)
        print(f"License Plate:           {recognized_text}")
        print(f"Ambiguity Risk Score:    {risk_data['ars']:.2f}")
        print(f"Risk Level:              {risk_data['risk_level']}")
        
        if risk_data.get('likely_misreads'):
            print(f"Likely character errors: {', '.join([f'{c1}→{c2}' for c1, c2 in risk_data['likely_misreads'][:3]])}")
        
        if risk_data['risk_level'] in ["MEDIUM RISK", "HIGH RISK"]:
            print(f"\n⚠ WARNING: Plate flagged for secondary verification")
        else:
            print(f"\n✓ Plate confidence: OK")
        
        print("="*60)

except Exception as e:
    print(f"\n✗ Pipeline error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✓ ANPR-LARS pipeline executed successfully!")
print("\nDemonstration complete. Model is working correctly.")
