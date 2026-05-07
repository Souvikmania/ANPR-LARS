import os
import cv2
import pandas as pd
import numpy as np
import argparse
from tqdm import tqdm
from pathlib import Path
import json
import sys
import datetime

# Ensure project root is in path
sys.path.append(os.getcwd())

from recognition.recognize_characters import CharacterRecognizer
from lars.candidate_generation import generate_candidates
from lars.lars_scoring import LARSGradientBoostingModel, resolve_best_candidate

def calculate_char_accuracy(gt, pred):
    if not gt or not pred: return 0.0
    matches = sum(1 for g, p in zip(gt, pred) if g == p)
    return matches / max(len(gt), len(pred))

def generate_html_report(df, report_dir):
    """Generates a rich HTML report with visual comparisons."""
    html_path = os.path.join(report_dir, "evaluation_report.html")
    
    # Calculate stats
    total = len(df)
    exact_acc = df['exact_match'].mean() * 100
    avg_char_acc = df['char_accuracy'].mean() * 100
    
    # Error Analysis
    errors = df[df['exact_match'] == False]
    
    rows_html = ""
    for _, row in df.iterrows():
        status_color = "#d4edda" if row['exact_match'] else "#f8d7da"
        rows_html += f"""
        <tr style="background-color: {status_color};">
            <td>{row['filename']}</td>
            <td><strong>{row['ground_truth']}</strong></td>
            <td>{row['final_plate']}</td>
            <td>{row['original_ocr']}</td>
            <td>{row['char_accuracy']:.1%}</td>
            <td>{row['risk']} ({row['lars_score']:.3f})</td>
        </tr>
        """

    html_template = f"""
    <html>
    <head>
        <title>ANPR-LARS Evaluation Report</title>
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; margin: 40px; background-color: #f4f7f6; }}
            .container {{ max-width: 1200px; margin: auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
            h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
            .stats-box {{ display: flex; gap: 20px; margin-bottom: 30px; }}
            .stat {{ flex: 1; padding: 20px; background: #ecf0f1; border-radius: 8px; text-align: center; }}
            .stat-val {{ font-size: 24px; font-weight: bold; color: #e67e22; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background-color: #3498db; color: white; }}
            .error-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🏆 ANPR-LARS Performance Report</h1>
            <p>Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <div class="stats-box">
                <div class="stat">
                    <div>Total Images</div>
                    <div class="stat-val">{total}</div>
                </div>
                <div class="stat" style="background: #e8f5e9;">
                    <div>Exact Match Accuracy</div>
                    <div class="stat-val">{exact_acc:.1f}%</div>
                </div>
                <div class="stat" style="background: #e3f2fd;">
                    <div>Character Accuracy</div>
                    <div class="stat-val">{avg_char_acc:.1f}%</div>
                </div>
            </div>

            <h2>Detailed Results</h2>
            <table>
                <thead>
                    <tr>
                        <th>File</th>
                        <th>Ground Truth</th>
                        <th>Prediction</th>
                        <th>Raw OCR</th>
                        <th>Char-Acc</th>
                        <th>LARS Risk</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
    </body>
    </html>
    """
    
    with open(html_path, "w", encoding='utf-8') as f:
        f.write(html_template)
    return html_path

def run_rich_evaluation(dataset_path, limit=None):
    os.makedirs("results", exist_ok=True)
    
    print(f"Initializing OCR + LARS System...")
    recognizer = CharacterRecognizer()
    lars_model = LARSGradientBoostingModel()
    
    img_dir = Path(dataset_path)
    image_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    if not image_files:
        print(f"No images found in {dataset_path}")
        return

    if limit: image_files = image_files[:limit]
    
    results = []
    print(f"Running Evaluation on {len(image_files)} samples...")
    
    for img_path in tqdm(image_files):
        filename = img_path.name
        # Filename Ground Truth Extraction: CHARS_INDEX.jpg
        gt_plate = filename.split('_')[0].upper()
        
        try:
            img = cv2.imread(str(img_path))
            if img is None: continue
            
            # Step 1: Run Primary OCR Ensemble
            ocr_res = recognizer.recognize(img)
            original_ocr = ocr_res.normalized_text if ocr_res.normalized_text else ""
            
            # Step 2: LARS Recovery
            candidates = generate_candidates(original_ocr)
            resolution = resolve_best_candidate(original_ocr, candidates, lars_model)
            
            pred_plate = resolution.get("best_plate", "").upper()
            lars_score = resolution.get("lars_score", 0.0)
            risk = resolution.get("risk", "UNKNOWN")
            
            exact_match = (gt_plate == pred_plate)
            char_acc = calculate_char_accuracy(gt_plate, pred_plate)
            
            results.append({
                "filename": filename,
                "ground_truth": gt_plate,
                "original_ocr": original_ocr,
                "final_plate": pred_plate,
                "exact_match": int(exact_match),
                "char_accuracy": char_acc,
                "lars_score": lars_score,
                "risk": risk
            })
            
        except Exception as e:
            print(f"Error on {filename}: {e}")

    if not results: return

    df = pd.DataFrame(results)
    html_report = generate_html_report(df, "results")
    
    print(f"\n======================================")
    print(f"📊 SUMMARY REPORT")
    print(f"======================================")
    print(f"Exact Match:     {df['exact_match'].mean():.2%}")
    print(f"Char Accuracy:   {df['char_accuracy'].mean():.2%}")
    print(f"Failures:        {(df['exact_match']==0).sum()}")
    print(f"Report:          {os.path.abspath(html_report)}")
    print(f"======================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/ocr_self_labeled")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    
    run_rich_evaluation(args.dataset, args.limit)
