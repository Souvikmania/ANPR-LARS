import os
import cv2
import shutil
from pathlib import Path

def is_valid_image(path):
    try:
        img = cv2.imread(str(path))
        if img is None: return False
        return True
    except: return False

def clean_yolo_dataset(source_root, target_root):
    # Scan train/images and valid/images
    for split in ["train", "valid"]:
        source_img_dir = Path(source_root) / split / "images"
        source_lbl_dir = Path(source_root) / split / "labels"
        
        target_img_dir = Path(target_root) / split / "images"
        target_lbl_dir = Path(target_root) / split / "labels"
        
        if not source_img_dir.exists():
            print(f"  Source directory not found: {source_img_dir}")
            continue
        
        os.makedirs(target_img_dir, exist_ok=True)
        os.makedirs(target_lbl_dir, exist_ok=True)
        
        print(f"[*] Cleaning {split} dataset in {source_img_dir}...")
        count = 0
        for ext in ["*.jpg", "*.png", "*.jpeg", "*.PNG", "*.JPG"]:
            for img_path in source_img_dir.glob(ext):
                lbl_path = source_lbl_dir / img_path.name.replace(img_path.suffix, ".txt")
                
                # Check for corruption
                if not is_valid_image(img_path):
                    continue
                    
                # Check for label existence
                if not lbl_path.exists():
                    continue
                
                # Copy to target
                shutil.copy(str(img_path), str(target_img_dir / img_path.name))
                shutil.copy(str(lbl_path), str(target_lbl_dir / lbl_path.name))
                count += 1
        print(f"  Migrated {count} images for {split}.")

# Clean and Migrate YOLO data from backup
source_data = "backup_old_dataset/dataset"
target_data = "dataset"
clean_yolo_dataset(source_data, target_data)
print("[*] YOLO Dataset clean and migrated.")
