import os
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm
from pathlib import Path

# Paths
HUGE_DIR = Path("external_repo/huge_dataset")
ARCHIVE_DIR = Path("external_repo/archive (1)")
DST_DIR = Path("datasets/plate_detection")

# Config
MAX_HUGE_LIMIT = 2500
ARCHIVE_OVERSAMPLE = 5

def convert_xml_to_yolo(xml_path, img_w, img_h):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    yolo_data = []
    
    for obj in root.findall('object'):
        bbox = obj.find('bndbox')
        if bbox is None: continue
        
        xmin = float(bbox.find('xmin').text)
        xmax = float(bbox.find('xmax').text)
        ymin = float(bbox.find('ymin').text)
        ymax = float(bbox.find('ymax').text)
        
        # YOLO Format: class x_center y_center width height (normalized)
        x_center = (xmin + xmax) / (2 * img_w)
        y_center = (ymin + ymax) / (2 * img_h)
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        
        yolo_data.append(f"0 {x_center} {y_center} {w} {h}")
    return yolo_data

def prepare_ultimate():
    # Clean workspace
    if DST_DIR.exists(): shutil.rmtree(DST_DIR)
    
    img_train = DST_DIR / "train" / "images"
    lbl_train = DST_DIR / "train" / "labels"
    img_train.mkdir(parents=True, exist_ok=True)
    lbl_train.mkdir(parents=True, exist_ok=True)
    
    # 1. Process Archive (1) - High Priority
    print("[*] Processing Archive (1) with oversampling...")
    xml_src = ARCHIVE_DIR / "Annotations" / "Annotations"
    img_src = ARCHIVE_DIR / "Indian_Number_Plates" / "Sample_Images"
    
    xml_files = list(xml_src.glob("*.xml"))
    for xml_file in tqdm(xml_files):
        img_file = img_src / (xml_file.stem + ".jpg")
        if not img_file.exists(): continue
        
        # Get dimensions for normalization
        import cv2
        img = cv2.imread(str(img_file))
        h, w, _ = img.shape
        
        yolo_lines = convert_xml_to_yolo(xml_file, w, h)
        if not yolo_lines: continue
        
        # Oversample
        for i in range(ARCHIVE_OVERSAMPLE):
            unique_name = f"priority_{xml_file.stem}_{i}"
            shutil.copy(img_file, img_train / f"{unique_name}.jpg")
            with open(lbl_train / f"{unique_name}.txt", 'w') as f:
                f.write("\n".join(yolo_lines))

    # 2. Process Huge Dataset - Breadth
    print(f"[*] Processing Huge Dataset (up to {MAX_HUGE_LIMIT} images)...")
    huge_img_src = HUGE_DIR / "train" / "images"
    huge_lbl_src = HUGE_DIR / "train" / "labels"
    
    if huge_img_src.exists():
        huge_images = list(huge_img_src.glob("*.jpg"))[:MAX_HUGE_LIMIT]
        for img_path in tqdm(huge_images):
            lbl_path = huge_lbl_src / (img_path.stem + ".txt")
            if not lbl_path.exists(): continue
            
            shutil.copy(img_path, img_train / img_path.name)
            shutil.copy(lbl_path, lbl_train / lbl_path.name)
            
    print(f"\n[+] ULTIMATE DATASET READY.")
    print(f"Total Images: {len(list(img_train.glob('*.jpg')))}")
    print(f"Total Labels: {len(list(lbl_train.glob('*.txt')))}")

if __name__ == "__main__":
    prepare_ultimate()
