import os
import shutil
import re
from pathlib import Path
from tqdm import tqdm
import random

def clean_crnn_dataset(output_root):
    """Clean the CRNN dataset by moving successfully labeled images from the unlabeled folder into train/val.

    This function is designed to be run after auto-labeling, so it only processes files in
    `dataset/crnn_data_final/unlabeled` (skipping those that still start with UNKNOWN).
    """
    output_path = Path(output_root)
    
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    unlabeled_dir = output_path / "unlabeled"
    noise_dir = output_path / "noise"
    
    for d in [train_dir, val_dir, unlabeled_dir, noise_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    files = list(unlabeled_dir.glob("*.jpg"))
    print(f"Total files in unlabeled: {len(files)}")
    
    labeled_data = []
    
    for f in tqdm(files):
        filename = f.name
        
        # Don’t touch still-unlabeled files
        if filename.startswith("UNKNOWN_"):
            continue
        
        # Extract label (part before the first underscore)
        parts = filename.split("_")
        label = parts[0].upper()
        # Clean label (only A-Z, 0-9)
        label = re.sub(r'[^A-Z0-9]', '', label)
        
        # Sanity check for license plate length
        if 3 <= len(label) <= 12:
            clean_name = f"{label}_{'_'.join(parts[1:])}"
            labeled_data.append((f, clean_name))
        else:
            # Move badly formatted labels into noise
            shutil.move(str(f), str(noise_dir / filename))
            
    # Split labeled data (80% train, 20% val)
    random.shuffle(labeled_data)
    split_idx = int(len(labeled_data) * 0.8)
    
    train_set = labeled_data[:split_idx]
    val_set = labeled_data[split_idx:]
    
    print(f"Moving {len(train_set)} to train...")
    for old_path, new_name in train_set:
        shutil.move(str(old_path), str(train_dir / new_name))
        
    print(f"Moving {len(val_set)} to val...")
    for old_path, new_name in val_set:
        shutil.move(str(old_path), str(val_dir / new_name))
        
    print("\n--- Summary ---")
    print(f"Labeled (Clean): {len(labeled_data)}")
    print(f"  -> Train: {len(train_set)}")
    print(f"  -> Val: {len(val_set)}")
    print(f"Unlabeled (still unlabeled): {len(list(unlabeled_dir.glob('*.jpg')))}")
    print(f"Noise/Trash: {len(list(noise_dir.glob('*.jpg')))}")
    print(f"Final dataset ready in: {output_root}")

if __name__ == "__main__":
    # After auto-labeling is complete, run this to move labeled images out of `unlabeled/`
    CRNN_OUT = r"c:\Users\souvi\Downloads\ANPR-LARS\dataset\crnn_data_final"
    clean_crnn_dataset(CRNN_OUT)
