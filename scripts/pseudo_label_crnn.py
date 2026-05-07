import os
import torch
import cv2
import numpy as np
import shutil
import re
from pathlib import Path
from tqdm import tqdm
import sys

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

from recognition.train_crnn import CRNN, CHAR_LIST, NUM_CLASSES
from utils.image_processing import preprocess_plate_image

def pseudo_label_dataset(model_path, source_dir, output_root):
    """
    Uses the trained CRNN model to label images in source_dir and move them
    to output_root/train and output_root/val.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = CRNN(num_classes=NUM_CLASSES)
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Prep Index Mapping
    idx2char = {idx + 1: char for idx, char in enumerate(CHAR_LIST)}
    idx2char[0] = '-' # Blank

    def decode(preds):
        _, preds_index = preds.max(2)
        preds_index = preds_index.squeeze(1).cpu().numpy()
        decoded = []
        for i in range(len(preds_index)):
            if preds_index[i] != 0:
                if i == 0 or preds_index[i] != preds_index[i-1]:
                    decoded.append(idx2char[preds_index[i]])
        return "".join(decoded)

    source_path = Path(source_dir)
    train_dir = Path(output_root) / "train"
    val_dir = Path(output_root) / "val"
    noise_dir = Path(output_root) / "noise"

    for d in [train_dir, val_dir, noise_dir]:
        d.mkdir(parents=True, exist_ok=True)

    files = list(source_path.glob("*.jpg"))
    print(f"Processing {len(files)} unlabeled images...")

    count = 0
    
    for f in tqdm(files):
        img = cv2.imread(str(f))
        if img is None: continue

        # Local preprocessing
        tensor_img = preprocess_plate_image(img, target_size=(128, 32))
        tensor_img = torch.tensor(tensor_img).unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(tensor_img)
            label = decode(preds)

        # Basic filtering: Indian/Common plate length
        if 4 <= len(label) <= 10:
            # Clean filename
            base = f.name.replace("UNKNOWN_", "")
            new_name = f"{label}_{base}"
            
            # 90/10 split for retraining
            target_dir = train_dir if np.random.rand() < 0.9 else val_dir
            shutil.move(str(f), str(target_dir / new_name))
            count += 1
        else:
            # Move to noise if it looks like junk
            shutil.move(str(f), str(noise_dir / f.name))

    print(f"\nFinished! Labeled {count} new images.")
    print(f" Retraining samples moved to: {output_root}")

if __name__ == "__main__":
    MODEL = r"c:\Users\souvi\Downloads\ANPR-LARS\models\crnn_ocr.pt"
    SOURCE = r"c:\Users\souvi\Downloads\ANPR-LARS\dataset\crnn_data_final\unlabeled"
    DEST = r"c:\Users\souvi\Downloads\ANPR-LARS\dataset\crnn_data_final"
    
    pseudo_label_dataset(MODEL, SOURCE, DEST)
