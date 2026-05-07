#!/usr/bin/env python3
"""
Batch processing script for ANPR pipeline.
Processes multiple images and exports results to CSV.
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

import cv2
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main_pipeline import ANPRLARSPipeline


def batch_process(
    input_dir: str,
    output_csv: str,
    plate_model: str = "models/plate_detector.pt",
    crnn_model: str = "models/crnn_ocr.pt",
    extensions: List[str] = None,
) -> None:
    """
    Process all images in a directory and save results to CSV.
    
    Args:
        input_dir: Directory containing input images
        output_csv: Path to output CSV file
        plate_model: Path to YOLO plate detector
        crnn_model: Path to CRNN OCR model
        extensions: Image file extensions to process (default: jpg, jpeg, png, bmp)
    """
    if extensions is None:
        extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    
    # Setup
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Load pipeline
    print(f"Loading models...")
    pipeline = ANPRLARSPipeline(plate_model_path=plate_model, crnn_model_path=crnn_model)
    
    # Find images
    image_files = []
    for ext in extensions:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    image_files = sorted(set(image_files))
    print(f"Found {len(image_files)} images to process")
    
    # Process and collect results
    all_results = []
    with tqdm(total=len(image_files), desc="Processing") as pbar:
        for image_path in image_files:
            try:
                results = pipeline.process_image(str(image_path))
                
                for plate_idx, result in enumerate(results):
                    row = {
                        "image_file": image_path.name,
                        "plate_number": plate_idx,
                        "bbox_x1": result["bbox"][0],
                        "bbox_y1": result["bbox"][1],
                        "bbox_x2": result["bbox"][2],
                        "bbox_y2": result["bbox"][3],
                        "detection_confidence": result["detection_confidence"],
                        "raw_ocr": result["raw_ocr_prediction"],
                        "ocr_confidence": result["ocr_sequence_confidence"],
                        "lars_corrected": result["lars_corrected_plate"],
                        "final_confidence": result["final_confidence"],
                        "risk_level": result["risk_level"],
                        "risk_score": result["risk_score"],
                    }
                    all_results.append(row)
            except Exception as e:
                print(f"\nError processing {image_path.name}: {e}")
            
            pbar.update(1)
    
    # Write CSV
    if all_results:
        keys = all_results[0].keys()
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nResults saved to: {output_csv}")
        print(f"Total detections: {len(all_results)}")
    else:
        print("No plates detected in any images")


def main():
    parser = argparse.ArgumentParser(description="Batch process images through ANPR-LARS pipeline")
    parser.add_argument("--input-dir", required=True, help="Directory containing images to process")
    parser.add_argument("--output-csv", required=True, help="Output CSV file for results")
    parser.add_argument("--plate-model", default="models/plate_detector.pt", help="YOLO plate detector weights")
    parser.add_argument("--crnn-model", default="models/crnn_ocr.pt", help="CRNN OCR weights")
    parser.add_argument("--extensions", nargs="+", default=[".jpg", ".jpeg", ".png", ".bmp"], 
                       help="Image extensions to process")
    
    args = parser.parse_args()
    
    batch_process(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        plate_model=args.plate_model,
        crnn_model=args.crnn_model,
        extensions=args.extensions,
    )


if __name__ == "__main__":
    main()
