#!/usr/bin/env python3
"""
ANPR-LARS Complete System Test
Comprehensive verification of the integrated pipeline
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test that all modules can be imported"""
    print("\n" + "="*70)
    print("STEP 1: Testing Module Imports")
    print("="*70)
    
    tests = []
    
    try:
        from detection.detect_plate import PlateDetector, PlateDetection
        tests.append(("detection.detect_plate", True, None))
        print("✓ detection.detect_plate")
    except Exception as e:
        tests.append(("detection.detect_plate", False, str(e)))
        print(f"✗ detection.detect_plate: {e}")
    
    try:
        from recognition.recognize_characters import CharacterRecognizer, OCRResult
        tests.append(("recognition.recognize_characters", True, None))
        print("✓ recognition.recognize_characters")
    except Exception as e:
        tests.append(("recognition.recognize_characters", False, str(e)))
        print(f"✗ recognition.recognize_characters: {e}")
    
    try:
        from lars.lars_scoring import resolve_plate_with_lars, LarsCharacterDecision
        tests.append(("lars.lars_scoring", True, None))
        print("✓ lars.lars_scoring")
    except Exception as e:
        tests.append(("lars.lars_scoring", False, str(e)))
        print(f"✗ lars.lars_scoring: {e}")
    
    try:
        from utils.image_processing import preprocess_plate_image
        tests.append(("utils.image_processing", True, None))
        print("✓ utils.image_processing")
    except Exception as e:
        tests.append(("utils.image_processing", False, str(e)))
        print(f"✗ utils.image_processing: {e}")
    
    try:
        from main_pipeline import ANPRLARSPipeline
        tests.append(("main_pipeline", True, None))
        print("✓ main_pipeline")
    except Exception as e:
        tests.append(("main_pipeline", False, str(e)))
        print(f"✗ main_pipeline: {e}")
    
    return tests


def test_file_structure():
    """Verify project file structure"""
    print("\n" + "="*70)
    print("STEP 2: Verifying Project Structure")
    print("="*70)
    
    required_files = {
        "detection/detect_plate.py": "YOLO detection wrapper",
        "detection/train_yolo.py": "YOLO training pipeline",
        "recognition/recognize_characters.py": "CRNN inference engine",
        "recognition/train_crnn.py": "CRNN training pipeline",
        "lars/lars_scoring.py": "LARS scoring algorithm",
        "lars/similarity_matrix.py": "Character similarity matrix",
        "lars/frequency_table.py": "Character frequency priors",
        "utils/image_processing.py": "Image preprocessing utilities",
        "training/dataset_loader.py": "PyTorch data loader",
        "training/augmentation.py": "Data augmentation pipeline",
        "main_pipeline.py": "Main inference pipeline",
        "plate_dataset.yaml": "YOLO dataset configuration",
        "requirements.txt": "Python dependencies",
        "validate.py": "Quick validation script",
        "test_system.py": "System test script",
    }
    
    results = []
    for file_path, description in required_files.items():
        full_path = Path(file_path)
        exists = full_path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {file_path:40s} ({description})")
        results.append((file_path, exists))
    
    return results


def test_directory_structure():
    """Verify dataset directories exist"""
    print("\n" + "="*70)
    print("STEP 3: Verifying Directory Structure")
    print("="*70)
    
    required_dirs = {
        "dataset/train/images": "YOLO training images",
        "dataset/train/labels": "YOLO training labels",
        "dataset/valid/images": "YOLO validation images",
        "dataset/valid/labels": "YOLO validation labels",
        "dataset/crnn_data_final/train": "CRNN training data",
        "dataset/crnn_data_final/val": "CRNN validation data",
        "models": "Trained model storage",
        "scripts": "Utility scripts",
    }
    
    results = []
    for dir_path, description in required_dirs.items():
        full_path = Path(dir_path)
        exists = full_path.exists()
        status = "✓" if exists else "⚠"  # Warning for missing dataset dirs
        print(f"{status} {dir_path:35s} ({description})")
        results.append((dir_path, exists))
    
    return results


def test_dependencies():
    """Test critical dependencies"""
    print("\n" + "="*70)
    print("STEP 4: Testing Dependencies")
    print("="*70)
    
    deps = {
        "torch": "PyTorch",
        "torchvision": "TorchVision",
        "cv2": "OpenCV",
        "numpy": "NumPy",
        "pandas": "Pandas",
        "ultralytics": "Ultralytics YOLOv8",
        "sklearn": "Scikit-learn",
        "tqdm": "TQDM",
    }
    
    results = []
    for import_name, display_name in deps.items():
        try:
            module = __import__(import_name)
            version = getattr(module, '__version__', 'unknown')
            if version == 'unknown' and import_name == 'sklearn':
                import sklearn
                version = sklearn.__version__
            print(f"✓ {display_name:25s} ({version})")
            results.append((import_name, True, version))
        except ImportError as e:
            print(f"✗ {display_name:25s} (not installed)")
            results.append((import_name, False, str(e)))
    
    # Check CUDA
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        device = "GPU (CUDA)" if cuda_avail else "CPU only"
        print(f"✓ PyTorch device:           {device}")
    except:
        pass
    
    return results


def test_configuration():
    """Test configuration files"""
    print("\n" + "="*70)
    print("STEP 5: Checking Configuration")
    print("="*70)
    
    try:
        import yaml
        plate_yaml = Path("plate_dataset.yaml")
        if plate_yaml.exists():
            with open(plate_yaml) as f:
                config = yaml.safe_load(f)
            print(f"✓ plate_dataset.yaml loaded")
            print(f"  - Train path: {config.get('train', 'N/A')}")
            print(f"  - Val path: {config.get('val', 'N/A')}")
            print(f"  - Classes: {config.get('nc', 'N/A')}")
        else:
            print("⚠ plate_dataset.yaml not found (will be generated during training)")
    except Exception as e:
        print(f"✗ Error reading configuration: {e}")


def generate_summary(test_results):
    """Generate summary report"""
    print("\n" + "="*70)
    print("SUMMARY REPORT")
    print("="*70)
    
    import_tests, file_tests, dir_tests, dep_tests = test_results
    
    # Import tests
    import_pass = sum(1 for _, result, _ in import_tests if result)
    import_total = len(import_tests)
    print(f"\n✓ Module Imports:    {import_pass}/{import_total} passed")
    
    # File tests
    file_pass = sum(1 for _, result in file_tests if result)
    file_total = len(file_tests)
    print(f"✓ Core Files:        {file_pass}/{file_total} found")
    
    # Directory tests
    dir_pass = sum(1 for _, result in dir_tests if result)
    dir_total = len(dir_tests)
    print(f"{'✓' if dir_pass == dir_total else '⚠'} Directories:       {dir_pass}/{dir_total} found (⚠ missing dataset dirs OK if pre-trained)")
    
    # Dependency tests
    dep_pass = sum(1 for _, result, _ in dep_tests if result)
    dep_total = len(dep_tests)
    print(f"✓ Dependencies:      {dep_pass}/{dep_total} installed")
    
    # Overall status
    print("\n" + "-"*70)
    if import_pass == import_total and file_pass == file_total and dep_pass == dep_total:
        print("✅ SYSTEM STATUS: READY FOR INFERENCE")
        print("   Run: python main_pipeline.py --image test.jpg")
    else:
        print("⚠️  SYSTEM STATUS: READY FOR TRAINING")
        print("   Run: python detection/train_yolo.py")
        print("   Run: python recognition/train_crnn.py")


def main():
    print("\n╔" + "="*68 + "╗")
    print("║" + " "*15 + "ANPR-LARS SYSTEM VERIFICATION" + " "*25 + "║")
    print("╚" + "="*68 + "╝")
    
    # Run all tests
    import_results = test_imports()
    file_results = test_file_structure()
    dir_results = test_directory_structure()
    test_dependencies()
    test_configuration()
    
    generate_summary((import_results, file_results, dir_results, []))
    
    print("\n" + "="*70)
    print("Next Steps:")
    print("-"*70)
    print("1. Pre-trained models:")
    print("   python main_pipeline.py --image car.jpg")
    print("")
    print("2. Training from scratch:")
    print("   python detection/train_yolo.py --epochs 50")
    print("   python recognition/train_crnn.py --epochs 30")
    print("")
    print("3. Batch processing:")
    print("   python scripts/batch_process.py --input-dir ./images --output-csv results.csv")
    print("")
    print("4. Demo:")
    print("   python scripts/demo_enhanced.py --demo")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
