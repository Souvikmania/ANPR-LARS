import os
import cv2
import sys
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
import argparse

# Ensure project root is in path
sys.path.append(os.getcwd())

from detection.detect_plate import PlateDetector
from recognition.recognize_characters import CharacterRecognizer
from lars.candidate_generation import generate_candidates
from lars.lars_scoring import LARSGradientBoostingModel, resolve_best_candidate
from database.db_manager import DatabaseManager
from fingerprint.fingerprint_extractor import FingerprintExtractor

class ANPR_LARS_Master:
    """The Complete Master Pipeline: Detection -> Recognition -> LARS -> Forgery Detection -> Database."""
    
    def __init__(self, confidence_threshold: float = 0.65):
        """Initialize Master Pipeline Components.
        
        Args:
            confidence_threshold: Confidence threshold for plate detection (0.0-1.0)
        """
        print("[*] Initializing Master Pipeline Components...")
        # 1. Models (Using Absolute Paths for Stability)
        model_root = Path("C:/Users/souvi/Downloads/ANPR-LARS/models")
        self.detector = PlateDetector(model_path=str(model_root / "plate_detector.pt"), 
                                      confidence_threshold=confidence_threshold)
        self.detector.model.to('cpu') 
        self.recognizer = CharacterRecognizer(model_path="models/crnn_ocr.pt")
        self.recognizer.device = torch.device('cpu')
        if self.recognizer.crnn: self.recognizer.crnn.to('cpu') 
        self.lars_model = LARSGradientBoostingModel() 
        self.fingerprint_extractor = FingerprintExtractor()
        self.fingerprint_extractor.device = torch.device('cpu')
        self.fingerprint_extractor.extractor.to('cpu') 
        
        # 2. Database
        self.db = DatabaseManager()
        print("[+] Master Pipeline Ready.")

    def process_image(self, image_path: str):
        print(f"\n[*] Processing Image: {image_path}")
        img = cv2.imread(image_path)
        if img is None:
            print(f"[!] Error: Could not read image {image_path}")
            return None

        # 1. Detection
        detections = self.detector.detect(img)
        if not detections:
            print("[!] No license plates detected.")
            return None
            
        final_results = []
        for det in detections:
            # 2. Recognition (Ensemble + CLAHE + Sharpening)
            ocr_res = self.recognizer.recognize(det.plate_image)
            raw_text = ocr_res.normalized_text
            
            # 3. LARS Recovery (Format checking + Bigram correction)
            candidates = generate_candidates(raw_text)
            resolution = resolve_best_candidate(raw_text, candidates, self.lars_model)
            
            best_plate = resolution.get("best_plate", "")
            lars_score = resolution.get("lars_score", 0.0)
            risk = resolution.get("risk", "UNKNOWN")
            
            # 4. Fingerprint Extraction (Vehicle uniqueness check)
            fingerprint = self.fingerprint_extractor.extract_fingerprint(det.plate_image)
            
            # 5. Database Interaction & Forgery Detection
            # We compare the current fingerprint against historical data for this plate number
            is_forgery = self.db.check_forgery(best_plate, fingerprint)
            
            # 6. Save Log
            self.db.save_detection(best_plate, lars_score, risk, float(ocr_res.sequence_confidence), image_path)
            
            # 7. Add Fingerprint if NOT a forgery (to build history)
            if not is_forgery:
                self.db.add_fingerprint(best_plate, fingerprint)

            # Package result
            res = {
                "plate": best_plate,
                "raw_ocr": raw_text,
                "lars_score": lars_score,
                "risk": risk,
                "forgery_detected": is_forgery,
                "bbox": det.bbox
            }
            final_results.append(res)
            
            # Print Console Summary
            self._print_summary(res)
            
        return final_results

    def _print_summary(self, res):
        print(f"----------------------------------------")
        print(f"PLATE DETECTED: {res['plate']}")
        print(f"Raw OCR Result: {res['raw_ocr']}")
        print(f"LARS Risk:      {res['risk']} ({res['lars_score']:.4f})")
        if res['forgery_detected']:
            print(f"[!] ALERT: Potential Forgery Detected! Fingerprint mismatch.")
        else:
            print(f"[+] Fingerprint Verified.")
        print(f"----------------------------------------")

def main():
    parser = argparse.ArgumentParser(description="Run the Full Master ANPR-LARS Pipeline.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output-dir", default="results", help="Directory to save output visualizations")
    args = parser.parse_args()

    master = ANPR_LARS_Master()
    results = master.process_image(args.image)
    
    if results:
        print(f"[*] Processed {len(results)} plates successfully.")

if __name__ == "__main__":
    main()
