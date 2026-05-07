#!/usr/bin/env python3
"""
Quick YOLO Plate Detector Training Script
Trains YOLOv8n on license plate dataset (430 training, 130 validation images)
Estimated time: 30-60 minutes on CPU
"""

import os
import torch
from ultralytics import YOLO

def main():
    print("=" * 60)
    print("ANPR-LARS: YOLO PLATE DETECTOR TRAINING")
    print("=" * 60)
    
    # Check GPU availability
    gpu_available = torch.cuda.is_available()
    device = "0" if gpu_available else "cpu"
    print(f"Device: {'GPU' if gpu_available else 'CPU'}")
    print()
    
    # Dataset info
    yaml_path = "plate_dataset.yaml"
    print(f"Dataset YAML: {yaml_path}")
    print(f"Training images: ~430")
    print(f"Validation images: ~130")
    print()
    
    # Load pretrained YOLOv8n model
    print("Loading YOLOv8n (pretrained)...")
    model = YOLO("yolov8n.pt")
    print("✓ Model loaded")
    print()
    
    # Training parameters
    print("Starting training...")
    print("-" * 60)
    
    results = model.train(
        data=yaml_path,
        epochs=50,              # 50 epochs should give good results
        imgsz=640,              # Standard YOLO image size
        batch=16,               # Batch size (reduce if OOM)
        device=device,          # GPU or CPU
        patience=10,            # Early stopping patience
        save=True,              # Save best model
        project="runs/detect",
        name="plate_detection",
        exist_ok=True,
        verbose=True,
        optimizer='AdamW',      # Better optimizer
        lr0=0.001,              # Initial learning rate
        lrf=0.01,               # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        box=7.5,                # Box loss gain
        cls=0.5,                # Class loss gain
        mosaic=1.0,             # Data augmentation
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        perspective=0.0,
    )
    
    print("-" * 60)
    print()
    print("✓ Training completed!")
    print()
    
    # Save the best model to the project location
    print("Saving trained model to models/plate_detector.pt...")
    best_model_path = "runs/detect/plate_detection/weights/best.pt"
    
    if os.path.exists(best_model_path):
        os.makedirs("models", exist_ok=True)
        import shutil
        shutil.copy(best_model_path, "models/plate_detector.pt")
        print("✓ Model saved to models/plate_detector.pt")
        print()
        print("=" * 60)
        print("TRAINING SUCCESSFUL!")
        print("=" * 60)
        print()
        print("Your YOLO plate detector is now trained!")
        print("The detection module will automatically use it.")
        print()
        print("Next: Test with real images")
        print("  python test_system.py")
    else:
        print("⚠ Best model not found. Check training output.")

if __name__ == "__main__":
    main()
