import os
import sys
import random
import string
from pathlib import Path
import cv2
import numpy as np
import shutil

# Ensure current directory is in path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from training.synthetic_plate_dataset import render_indian_plate, sample_indian_plate_string

# Create structure
target_dir = "crnn_data/images"
if os.path.exists(target_dir):
    shutil.rmtree(target_dir)
os.makedirs(target_dir, exist_ok=True)

# Generate 5000 images in PLATE_INDEX.jpg format
sample_count = 5000
labels_path = "crnn_data/labels.txt"
labels_file = open(labels_path, "w")

print(f"[*] Generating {sample_count} OCR samples for Evaluation Logic...")
for i in range(sample_count):
    label = sample_indian_plate_string()
    image = render_indian_plate(label)
    # Filename format: PLATE_INDEX.jpg (e.g. MH12DE1433_0001.jpg)
    # This matches the evaluate_accuracy.py logic: gt = filename.split('_')[0]
    filename = f"{label}_{i:04d}.jpg"
    cv2.imwrite(os.path.join(target_dir, filename), image)
    labels_file.write(f"images/{filename} {label}\n")
    if i % 1000 == 0: print(f"  Processed {i}/{sample_count}...")

labels_file.close()
print(f"[*] Success! OCR Evaluation dataset ready.")
