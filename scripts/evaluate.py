#!/usr/bin/env python3
"""
Evaluation script for ANPR pipeline.
Computes metrics and visualizes results.
"""

import argparse
import os
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import numpy as np
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from main_pipeline import ANPR_LARS_Pipeline


def visualize_detection(
    image: np.ndarray,
    results: List[Dict],
    output_path: str = None,
) -> np.ndarray:
    """
    Draw detection boxes and labels on image.
    """
    annotated = image.copy()
    
    for result in results:
        # Check if we have bbox, otherwise skip or use defaults
        if "bbox" in result:
            x1, y1, x2, y2 = result["bbox"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        else:
            x1, y1 = 10, 30
        
        # Draw label
        label = f"{result['final_plate']} ({result['confidence']:.2f})"
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        
        # Draw risk level
        risk_color = {"LOW_RISK": (0, 255, 0), "MEDIUM_RISK": (0, 165, 255), "HIGH_RISK": (0, 0, 255)}
        risk_label = f"{result['risk']}: {result['lars_score']:.3f}"
        cv2.putText(
            annotated,
            risk_label,
            (x1, y1 + 40), # Move down if no bbox
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            risk_color.get(result["risk"], (255, 255, 255)),
            1,
        )
    
    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"Saved visualization to: {output_path}")
    
    return annotated


def evaluate_directory(
    input_dir: str,
    output_dir: str = None,
    plate_model: str = "models/plate_detector.pt",
    crnn_model: str = "models/crnn_ocr.pt",
) -> None:
    """
    Evaluate pipeline on a directory of images.
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Setup output
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = None
    
    # Load pipeline
    print(f"Loading models...")
    pipeline = ANPR_LARS_Pipeline(plate_model=plate_model)
    
    # Find images
    image_files = sorted(list(input_path.glob("*.jpg")) + list(input_path.glob("*.png")) + list(input_path.glob("*.jpeg")))
    print(f"Found {len(image_files)} images")
    
    # Process and evaluate
    total_plates = 0
    low_risk = 0
    medium_risk = 0
    high_risk = 0
    avg_confidence = 0.0
    
    for image_path in tqdm(image_files, desc="Evaluating"):
        try:
            image = cv2.imread(str(image_path))
            results = pipeline.analyze_image(str(image_path))
            
            if isinstance(results, dict) and "error" in results:
                continue

            # Visualize if output dir specified
            if output_path:
                viz_path = output_path / f"viz_{image_path.stem}.jpg"
                visualize_detection(image, results, str(viz_path))
            
            # Collect statistics
            for result in results:
                total_plates += 1
                avg_confidence += result["confidence"]
                
                risk = result["risk"]
                if risk == "LOW_RISK":
                    low_risk += 1
                elif risk == "MEDIUM_RISK":
                    medium_risk += 1
                else:
                    high_risk += 1
        
        except Exception as e:
            print(f"Error processing {image_path.name}: {e}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Total plates detected: {total_plates}")
    if total_plates > 0:
        print(f"Average confidence: {avg_confidence/total_plates:.4f}")
        print(f"\nRisk Distribution:")
        print(f"  LOW RISK:    {low_risk:3d} ({100*low_risk/total_plates:5.1f}%)")
        print(f"  MEDIUM RISK: {medium_risk:3d} ({100*medium_risk/total_plates:5.1f}%)")
        print(f"  HIGH RISK:   {high_risk:3d} ({100*high_risk/total_plates:5.1f}%)")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ANPR pipeline on image directory")
    parser.add_argument("--input-dir", required=True, help="Directory containing test images")
    parser.add_argument("--output-dir", default=None, help="Output directory for visualizations")
    parser.add_argument("--plate-model", default="models/plate_detector.pt", help="YOLO plate detector")
    parser.add_argument("--crnn-model", default="models/crnn_ocr.pt", help="CRNN OCR model")
    
    args = parser.parse_args()
    
    evaluate_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        plate_model=args.plate_model,
        crnn_model=args.crnn_model,
    )


if __name__ == "__main__":
    main()
