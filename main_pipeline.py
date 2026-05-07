import os
import sys
import argparse
import json
import cv2
from typing import List, Dict, Union

from detection.detect_plate import PlateDetector
from recognition.recognize_characters import CharacterRecognizer
from lars.lars_model import lars_score

class ANPR_LARS_Pipeline:
    def __init__(self, plate_model="models/plate_detector.pt", confidence_threshold=0.65):
        """Initialize ANPR-LARS pipeline.
        
        Args:
            plate_model: Path to plate detector model
            confidence_threshold: Confidence threshold for plate detection (0.0-1.0)
                                 Default 0.65 filters out false positives effectively
                                 Use 0.5 for permissive, 0.7+ for strict filtering
        """
        self.detector = PlateDetector(model_path=plate_model, confidence_threshold=confidence_threshold)
        self.recognizer = CharacterRecognizer()
        
    def analyze_image(self, image_path: str) -> Union[Dict, List[Dict]]:
        """
        STRICT RESEARCH PIPELINE
        1. YOLO Detection
        2. Plate Crop
        3. OCR (Character Recognition)
        4. LARS Risk Scoring
        """
        img = cv2.imread(image_path)
        if img is None: 
            return {"error": f"Could not read image: {image_path}"}
        
        detections = self.detector.detect(img)
        if not detections: 
            return {"error": "No plate detected"}
        
        results = []
        for det in detections:
            # 1. OCR (Sequence recognition)
            ocr_res = self.recognizer.recognize(det.plate_image)
            plate_string = ocr_res.normalized_text if ocr_res.normalized_text else ""
            
            # 2. LARS Risk Scoring (Raw prediction)
            lars_result = lars_score(plate_string)
            
            # FINAL OUTPUT
            px1, py1, px2, py2 = det.bbox
            res = {
                "plate": plate_string,
                "lars_score": lars_result["lars_score"],
                "risk": lars_result["risk"],
                "bbox": [px1, py1, px2, py2],
                "confidence": float(ocr_res.sequence_confidence),
                "final_plate": plate_string, # fallback for evaluation script
            }
            results.append(res)
            
        return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to vehicle image")
    parser.add_argument("--detector", default="models/plate_detector.pt", help="Path to plate detector model")
    parser.add_argument("--confidence", type=float, default=0.65, 
                       help="Confidence threshold for plate detection (0.0-1.0), default 0.65")
    args = parser.parse_args()
    
    pipeline = ANPR_LARS_Pipeline(plate_model=args.detector, confidence_threshold=args.confidence)
    final_results = pipeline.analyze_image(args.image)
    
    print("\n" + "="*50)
    print("      RESEARCH ANPR-LARS PIPELINE OUTPUT")
    print("="*50)
    
    if isinstance(final_results, list):
        for i, res in enumerate(final_results):
            print(f"\nPlate #{i+1}: {res['plate']}")
            print(f"  → LARS Score: {res['lars_score']:.4f}")
            print(f"  → Risk Level: {res['risk']}")
    else:
        print(json.dumps(final_results, indent=2))
    print("="*50 + "\n")
