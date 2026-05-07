import os
import cv2
import sys
from tqdm import tqdm
import torch

# Ensure we can import the project modules
sys.path.append(os.getcwd())
from recognition.recognize_characters import CharacterRecognizer
from detection.detect_plate import PlateDetector

# Paths for self-labeling
ROBOFLOW_DIR = r"c:\Users\souvi\Downloads\Indian License Plate Number.v1i.yolov8\train"
IMG_DIR = os.path.join(ROBOFLOW_DIR, "images")
LBL_DIR = os.path.join(ROBOFLOW_DIR, "labels")
OUT_DIR = os.path.join(os.getcwd(), "datasets", "ocr_self_labeled")

def self_label():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Use our optimized recognizer (ensemble)
    recognizer = CharacterRecognizer()
    
    # Use our padded detector logic for the crops
    detector = PlateDetector() 

    image_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Starting self-labeling for {len(image_files)} images...")
    
    count = 0
    for img_name in tqdm(image_files):
        img_path = os.path.join(IMG_DIR, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
        
        # Method 1: Use the detector to find and crop plates with our specialized padding
        detections = detector.detect(img)
        
        for i, det in enumerate(detections):
            # Run our fixed/optimized OCR ensemble
            ocr_res = recognizer.recognize(det.plate_image)
            plate_text = ocr_res.normalized_text
            
            # Clean up the text for filename safety
            clean_text = "".join(c for c in plate_text if c.isalnum()).upper()
            
            if len(clean_text) >= 7: # Only save if we got a reasonably long plate sequence
                out_name = f"{clean_text}_{count}.jpg"
                out_path = os.path.join(OUT_DIR, out_name)
                # Save the crop for future CRNN training
                cv2.imwrite(out_path, cv2.cvtColor(det.plate_image, cv2.COLOR_RGB2BGR))
                count += 1

    print(f"Self-labeling finished! Created {count} OCR training samples in {OUT_DIR}.")

if __name__ == "__main__":
    self_label()
