import os
import cv2
import easyocr
from pathlib import Path
from tqdm import tqdm
import re
import shutil

def auto_label_dataset(image_dir, move_to_dir=None, max_labels=3500):
    """
    Uses EasyOCR to generate pseudo-labels for cropped plates with strict filtering.
    """
    import torch
    use_gpu = torch.cuda.is_available()
    reader = easyocr.Reader(['en'], gpu=use_gpu)
    
    path = Path(image_dir)
    # Process both UNKNOWN and already labeled but potentially noisy files
    image_files = list(path.glob("*.jpg"))
    
    if move_to_dir:
        move_path = Path(move_to_dir)
        move_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Auto-labeling up to {max_labels} images...")
    
    count = 0
    skipped = 0
    
    for img_file in tqdm(image_files):
        if count >= max_labels:
            print(f"Reached limit of {max_labels} labels.")
            break
            
        try:
            # Skip if it's already a good label (optional, but here we process all in source)
            results = reader.readtext(str(img_file))
            
            if not results:
                skipped += 1
                continue
            
            # Combine and clean
            full_text = "".join([res[1] for res in results]).upper()
            label = re.sub(r'[^A-Z0-9]', '', full_text)
            
            # Relaxed Plate Pattern
            if 3 <= len(label) <= 12:
                # Clean old status/UNKNOWN from name
                base_name = img_file.name
                if "UNKNOWN_" in base_name:
                    base_name = base_name.replace("UNKNOWN_", "")
                elif "_" in base_name and not base_name.startswith("UNKNOWN"):
                    # If it already had a label, strip it
                    base_name = "_".join(base_name.split("_")[1:])
                
                new_name = f"{label}_{base_name}"
                
                if move_to_dir:
                    new_path = move_path / new_name
                    shutil.copy(str(img_file), str(new_path))
                else:
                    new_path = img_file.parent / new_name
                    os.rename(str(img_file), str(new_path))
                
                print(f"Labeled: {img_file.name} -> {label}")
                count += 1
            else:
                skipped += 1
                
        except Exception as e:
            print(f"Error labeling {img_file}: {e}")

    print(f"Done! Labeled {count} images. Skipped {skipped}.")

if __name__ == "__main__":
    # Point to the unlabeled images from our cleaning step
    unlabeled_source = r"c:\Users\souvi\Downloads\ANPR-LARS\dataset\crnn_data_final\unlabeled"
    # Target approximately 2000 more labels to reach ~3500 total in the dataset
    auto_label_dataset(unlabeled_source, max_labels=2000)
