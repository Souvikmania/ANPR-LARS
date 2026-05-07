#!/usr/bin/env python3
"""
Dataset Preparation Script for ANPR-LARS Training
This script helps prepare datasets for YOLO and CRNN training.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import shutil
import random
from tqdm import tqdm

def prepare_ccpd_dataset(ccpd_path, output_path):
    """
    Prepare CCPD dataset for YOLO training.
    CCPD format: filename contains bounding box info.
    """
    print("Preparing CCPD dataset...")

    # CCPD filename format: province-city-color-day-month-hour-minute-second-millisecond-x1-y1-x2-y2-plate.jpg
    # Example: 02-SU-2019-09-10-10-59-44-509_008-010-017-019-028-034-043-047.jpg

    images_dir = Path(ccpd_path)
    output_images = Path(output_path) / "images"
    output_labels = Path(output_path) / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))

    for img_path in tqdm(image_files[:1000]):  # Process first 1000 images for demo
        try:
            # Parse filename for bounding box
            filename = img_path.stem
            parts = filename.split('-')

            if len(parts) < 9:
                continue

            # Extract coordinates (format varies, this is approximate)
            # For CCPD, coordinates are usually at the end
            coords_part = parts[-4:]  # Last 4 parts contain coordinates

            # Copy image
            shutil.copy(img_path, output_images / img_path.name)

            # Create YOLO format label (class x_center y_center width height)
            # For demo, create a dummy label - you'll need to parse actual coordinates
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]

            # Dummy plate location (center of image)
            x_center, y_center = 0.5, 0.5
            width, height = 0.8, 0.1  # 80% width, 10% height

            label_file = output_labels / f"{img_path.stem}.txt"
            with open(label_file, 'w') as f:
                f.write(f"0 {x_center} {y_center} {width} {height}\n")

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    print(f"Prepared {len(list(output_images.glob('*')))} images for YOLO training")

def create_synthetic_crnn_data(output_dir, num_samples=1000):
    """
    Create synthetic license plate images for CRNN training.
    """
    print("Creating synthetic CRNN training data...")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Indian license plate formats
    formats = [
        lambda: f"MH{random.randint(10,99)}{chr(random.randint(65,90))}{random.randint(1000,9999)}",
        lambda: f"DL{random.randint(1,99)}{chr(random.randint(65,90))}{chr(random.randint(65,90))}{random.randint(1000,9999)}",
        lambda: f"WB{random.randint(1,99)}{chr(random.randint(65,90))}{random.randint(1000,9999)}",
        lambda: f"KA{random.randint(1,99)}{chr(random.randint(65,90))}{random.randint(1000,9999)}",
    ]

    for i in tqdm(range(num_samples)):
        # Generate random plate text
        plate_text = random.choice(formats)()

        # Create synthetic image
        img = np.ones((64, 256, 3), dtype=np.uint8) * 255  # White background

        # Add some noise/pattern to simulate plate background
        for _ in range(50):
            cv2.circle(img, (random.randint(0,256), random.randint(0,64)),
                      random.randint(1,3), (200,200,200), -1)

        # Draw plate border
        cv2.rectangle(img, (10, 10), (246, 54), (0,0,0), 2)

        # Draw text
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, plate_text, (20, 40), font, 1, (0,0,0), 2)

        # Save image with filename as label
        filename = f"{plate_text}_{i}.jpg"
        cv2.imwrite(str(output_dir / filename), img)

    print(f"Created {num_samples} synthetic license plate images")

def split_dataset(source_dir, train_dir, valid_dir, split_ratio=0.8):
    """
    Split dataset into train/validation sets.
    """
    print("Splitting dataset into train/validation...")

    source_path = Path(source_dir)
    train_path = Path(train_dir)
    valid_path = Path(valid_dir)

    # Get all image files
    image_files = list(source_path.glob("*.jpg")) + list(source_path.glob("*.png"))
    random.shuffle(image_files)

    split_idx = int(len(image_files) * split_ratio)
    train_files = image_files[:split_idx]
    valid_files = image_files[split_idx:]

    # Copy files
    for files, dest in [(train_files, train_path), (valid_files, valid_path)]:
        dest.mkdir(parents=True, exist_ok=True)
        for img_file in files:
            shutil.copy(img_file, dest / img_file.name)

            # Copy corresponding label if it exists
            label_file = source_path / f"{img_file.stem}.txt"
            if label_file.exists():
                shutil.copy(label_file, dest / label_file.name)

    print(f"Train: {len(train_files)} images, Valid: {len(valid_files)} images")

if __name__ == "__main__":
    print("ANPR-LARS Dataset Preparation Tool")
    print("=" * 40)

    # Create synthetic CRNN data
    create_synthetic_crnn_data("crnn_data", num_samples=2000)

    # For YOLO, you'll need to download real datasets
    print("\nFor YOLO training, please download datasets from:")
    print("1. CCPD: https://github.com/detectRecog/CCPD")
    print("2. UFPR-ALPR: https://web.inf.ufpr.br/vri/databases/ufpr-alpr/")
    print("3. Kaggle ANPR datasets")

    print("\nThen run:")
    print("python prepare_dataset.py --ccpd-path /path/to/ccpd --output dataset/train")
    print("python prepare_dataset.py --ccpd-path /path/to/ccpd --output dataset/valid")