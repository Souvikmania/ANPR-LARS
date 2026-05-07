import os
import cv2
import pandas as pd
import numpy as np
import argparse
from tqdm import tqdm
from pathlib import Path
import json
import sys

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from recognition.recognize_characters import CharacterRecognizer
from lars.lars_model import lars_score

def calculate_char_accuracy(gt, pred):
    if not gt: return 0.0
    if not pred: return 0.0
    matches = sum(1 for g, p in zip(gt, pred) if g == p)
    return matches / max(len(gt), len(pred))

def run_evaluation(dataset_path, limit=None):
    print(f"Initializing OCR + LARS Evaluation (Strict Research Mode)...")
    recognizer = CharacterRecognizer()
    
    img_dir = Path(dataset_path)
    image_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    
    if limit: image_files = image_files[:limit]
    
    results = []
    
    print(f"Starting evaluation on {len(image_files)} images...")
    
    for img_path in tqdm(image_files):
        filename = img_path.name
        # Format: PLATE_INDEX.jpg (e.g. MH12DE1433_0001.jpg)
        gt_plate = filename.split('_')[0].upper()
        
        try:
            img = cv2.imread(str(img_path))
            if img is None: continue
            
            ocr_res = recognizer.recognize(img)
            original_ocr = ocr_res.normalized_text if ocr_res.normalized_text else ""
            
            resolution = lars_score(original_ocr)
            
            pred_plate = resolution.get("plate", "").upper()
            confidence = float(ocr_res.sequence_confidence)
            l_score = resolution.get("lars_score", 0.0)
            risk = resolution.get("risk", "UNKNOWN")
            
            exact_match = (gt_plate == pred_plate)
            char_acc = calculate_char_accuracy(gt_plate, pred_plate)
            
            results.append({
                "filename": filename,
                "ground_truth": gt_plate,
                "original_ocr": original_ocr,
                "final_plate": pred_plate,
                "exact_match": exact_match,
                "char_accuracy": char_acc,
                "confidence": confidence,
                "lars_score": l_score,
                "risk": risk
            })
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    if not results:
        print("[!] No results were processed. Check dataset path.")
        return

    df = pd.DataFrame(results)
    total = len(df)
    exact_matches = df['exact_match'].sum()
    avg_char_acc = df['char_accuracy'].mean()
    
    # Save Report
    os.makedirs("results", exist_ok=True)
    report = f"""# FINAL ANPR + LARS Accuracy Evaluation Report
Total Images:          {total}
Exact Match Accuracy:  {exact_matches/total:.2%} ({exact_matches}/{total})
Char-Level Accuracy:   {avg_char_acc:.2%}
"""
    with open("results/accuracy_report.txt", "w") as f: f.write(report)
    df[df['exact_match'] == False].to_csv("results/errors.csv", index=False)
    
    print(f"\nExact Match Accuracy: {exact_matches/total:.2%}")
    print(f"Report saved to results/accuracy_report.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/crnn_data_final/train")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    run_evaluation(args.dataset, args.limit)
