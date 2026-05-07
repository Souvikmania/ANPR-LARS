#!/usr/bin/env python3
"""
ANPR-LARS Quick Validation
Minimal validation to ensure system is working
"""

import sys
import os

print("\n" + "="*60)
print("ANPR-LARS SYSTEM VALIDATION")
print("="*60 + "\n")

# Test 1: Check Python version
print("[1] Checking Python version...")
if sys.version_info >= (3, 8):
    print(f"[OK] Python {sys.version_info.major}.{sys.version_info.minor} - OK\n")
else:
    print(f"[FAIL] Python version too old (requires 3.8+)\n")
    sys.exit(1)

# Test 2: Check module imports
print("[2] Checking critical imports...")
try:
    import torch
    print(f"[OK] PyTorch {torch.__version__}")
except:
    print("[FAIL] PyTorch not found")
    sys.exit(1)

try:
    import cv2
    print(f"[OK] OpenCV {cv2.__version__}")
except:
    print("[FAIL] OpenCV not found")
    sys.exit(1)

try:
    import numpy as np
    print(f"[OK] NumPy {np.__version__}")
except:
    print("[FAIL] NumPy not found")
    sys.exit(1)

try:
    from ultralytics import YOLO
    print("[OK] YOLOv8")
except:
    print("[WARN] YOLOv8 not available (will use fallback)")

print()

# Test 3: Check project structure
print("[3] Checking project structure...")
required_files = [
    "detection/detect_plate.py",
    "recognition/recognize_characters.py",
    "lars/lars_scoring.py",
    "main_pipeline.py",
]

all_exist = True
for file in required_files:
    if os.path.exists(file):
        print(f"[OK] {file}")
    else:
        print(f"[FAIL] {file} - MISSING")
        all_exist = False

if not all_exist:
    print("\n[FAIL] Project files incomplete")
    sys.exit(1)

print()

# Test 4: Import main modules
print("[4] Testing module imports...")
try:
    from detection.detect_plate import PlateDetector
    print("[OK] Detection module")
except Exception as e:
    print(f"[FAIL] Detection module: {e}")
    sys.exit(1)

try:
    from recognition.recognize_characters import CharacterRecognizer
    print("[OK] Recognition module")
except Exception as e:
    print(f"[FAIL] Recognition module: {e}")
    sys.exit(1)

try:
    from lars.lars_scoring import LARSGradientBoostingModel
    print("[OK] LARS scoring module")
except Exception as e:
    print(f"[FAIL] LARS scoring module: {e}")
    sys.exit(1)

print()

# Test 5: Quick functional test
print("[5] Running functional test...")
try:
    from lars.lars_scoring import resolve_best_candidate, LARSGradientBoostingModel
    model = LARSGradientBoostingModel()
    # Simple check if extract_lars_features works via a proxy or direct call
    from lars.feature_extractor import extract_lars_features
    features = extract_lars_features("MH12AB5678")
    print(f"[OK] LARS feature extraction works")
    print(f"  Sample plate 'MH12AB5678': Features extracted: {len(features)}")
except Exception as e:
    print(f"[FAIL] LARS functional test failed: {e}")
    sys.exit(1)

print()

# Test 6: Check optional models
print("[6] Checking pre-trained models...")
if os.path.exists("models/crnn_ocr.pt"):
    print("[OK] CRNN model found (models/crnn_ocr.pt)")
else:
    print("[WARN] CRNN model not found (will use fallback)")

if os.path.exists("models/plate_detector.pt"):
    print("[OK] YOLOv8 model found (models/plate_detector.pt)")
else:
    print("[WARN] YOLOv8 model not found (will use fallback)")

print()

# Final status
print("="*60)
print("[OK] SYSTEM VALIDATION PASSED")
print("="*60)
print("\nYour ANPR-LARS system is ready to run!")
print("\nQuick start:")
print("  python test_system.py         (full test)")
print("  python demo.py                (interactive demo)")
print("  python main_pipeline.py       (full pipeline)")
print()
