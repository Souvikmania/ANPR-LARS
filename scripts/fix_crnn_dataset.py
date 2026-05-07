import os
import cv2
from pathlib import Path
from tqdm import tqdm

def crop_plates(image_dir, label_dir, output_dir):
    """
    Crops license plates from full images using YOLO labels.
    """
    image_path = Path(image_dir)
    label_path = Path(label_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
    print(f"Found {len(image_files)} images to process...")

    count = 0
    for img_file in tqdm(image_files):
        label_file = label_path / f"{img_file.stem}.txt"
        
        if not label_file.exists():
            continue

        img = cv2.imread(str(img_file))
        if img is None:
            continue
            
        h, w = img.shape[:2]

        with open(label_file, "r") as f:
            lines = f.readlines()
            
        for i, line in enumerate(lines):
            try:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                # YOLO format: class x_center y_center width height
                _, x_c, y_c, bw, bh = map(float, parts)
                
                # Convert to pixel coordinates
                x1 = int((x_c - bw/2) * w)
                y1 = int((y_c - bh/2) * h)
                x2 = int((x_c + bw/2) * w)
                y2 = int((y_c + bh/2) * h)
                
                # Clamp coordinates
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                
                # Save crop with UNIQUE name
                # Placeholder label: 'UNKNOWN'
                count += 1
                save_name = f"UNKNOWN_{img_file.stem}_{i}.jpg"
                cv2.imwrite(str(output_path / save_name), crop)
                
            except Exception as e:
                print(f"Error processing {img_file}: {e}")

    print(f"Successfully cropped {count} plates to {output_dir}")

if __name__ == "__main__":
    # Fix the user's dataset
    image_folder = r"C:\Users\souvi\Downloads\dataset\train\images"
    label_folder = r"C:\Users\souvi\Downloads\dataset\train\labels"
    output_folder = r"c:\Users\souvi\Downloads\ANPR-LARS\dataset\crnn_train"
    
    crop_plates(image_folder, label_folder, output_folder)
