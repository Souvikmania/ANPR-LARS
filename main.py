import argparse
import os
import sys
import json
import cv2
import numpy as np
from typing import Any, Dict, List, Union

# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from detection.detect_plate import PlateDetector
from post_ocr_correction import correct_plate_text
from recognition.recognize_characters import CharacterRecognizer
from lars.lars_model import STATE_CODES
from lars.lars_scoring import resolve_plate_with_lars

class ANPR_LARS_System:
    def __init__(self, plate_model: str = "models/plate_detector.pt", crnn_model: str = "models/crnn_ocr_indian_gpu_v3b.pt",
                 confidence_threshold: float = 0.65):
        """Initialize ANPR-LARS system
        
        Args:
            plate_model: Path to plate detector model
            crnn_model: Path to character recognition model
            confidence_threshold: Confidence threshold for plate detection (0.0-1.0)
        """
        # Mappings for project relative paths
        current_dir = os.path.dirname(os.path.abspath(__file__))
        p_path = os.path.join(current_dir, plate_model) if not os.path.isabs(plate_model) else plate_model
        c_path = os.path.join(current_dir, crnn_model) if not os.path.isabs(crnn_model) else crnn_model
        
        self.detector = PlateDetector(model_path=p_path, confidence_threshold=confidence_threshold)
        self.recognizer = CharacterRecognizer(model_path=c_path)

    def _finalize_result(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """
        FIXED: Properly calculates confidence and LARS risk score.
        Ensures all values are in valid ranges [0, 1].
        """
        # Get components
        det_conf = max(0.0, min(1.0, res.get("detection_confidence", 0.9)))
        
        lars_res = res.get("lars_resolution", {})
        basic_corr = res.get("basic_correction", {})
        
        # LARS score (risk): 0=safe, 1=risky
        lars_score = float(lars_res.get("lars_score", 0.5))
        lars_score = max(0.0, min(1.0, lars_score))
        
        # OCR confidence from basic correction
        ocr_conf = max(0.0, min(1.0, basic_corr.get("correction_confidence", 0.5)))
        
        # Get the corrected plate
        plate = res.get("corrected_plate", "")
        if not plate:
            plate = basic_corr.get("corrected_plate", "")
        
        # FINAL CONFIDENCE METRIC IMPL
        # Combines OCR confidence, Detection confidence, and inversely weights the LARS risk score
        # Using weights: 20% Detection, 60% OCR, 20% LARS certainty (1 - risk)
        lars_certainty = 1.0 - lars_score
        combined_confidence = (det_conf * 0.2) + (ocr_conf * 0.6) + (lars_certainty * 0.2)
        combined_confidence = max(0.0, min(1.0, combined_confidence))
        
        # FIXED RISK DETERMINATION - Use LARS score directly, not inverted
        # LARS already gives us a proper risk score from the trained model
        risk_score = lars_score
        
        # Determine risk level based on strictly tuned LARS score thresholds
        if risk_score >= 0.7:
            risk_level = "HIGH_RISK"
        elif risk_score >= 0.4:
            risk_level = "MEDIUM_RISK"
        else:
            risk_level = "LOW_RISK"
        
        # Store results
        res["confidence"] = combined_confidence
        res["lars_score"] = risk_score
        res["risk"] = risk_level
        res["corrected_plate"] = plate
        
        return res

    def analyze_crop(self, image_path: Union[str, np.ndarray]) -> Dict[str, object]:
        """Analyzes a pre-cropped plate image directly."""
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None: return {"error": f"Could not read image: {image_path}"}
        else:
            image = image_path
            
        # SAFETY PADDING: Add minimal border to help OCR edge cases without destroying aspect ratio
        h, w = image.shape[:2]
        pad = 5
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, 
                                 cv2.BORDER_CONSTANT, value=[0,0,0])
        
        # 1. OCR Recognition
        ocr_result = self.recognizer.recognize(image)
        
        # PROACTIVE NOISE FILTERING for LARS
        noise_words = ["INDIA", "IND"]
        for word in noise_words:
            if ocr_result.normalized_text.startswith(word):
                ocr_result.normalized_text = ocr_result.normalized_text[len(word):]
        
        # 2. LARS Advanced Resolution (Character-level)
        lars_res = resolve_plate_with_lars(ocr_result)
        
        # 3. Pattern-aware fallback (Windows)
        basic_correction = correct_plate_text(ocr_result)
        
        # Integrated choice
        final_p = lars_res["corrected_plate"]
        if basic_correction.get("correction_confidence", 0) > lars_res.get("confidence", 0) + 0.15:
            final_p = basic_correction["corrected_plate"]

        res = {
            "bbox": [0, 0, w, h],
            "detection_confidence": 1.0,
            "original_ocr": basic_correction["original_ocr"],
            "lars_resolution": lars_res,
            "basic_correction": basic_correction,
            "corrected_plate": final_p
        }
        return self._finalize_result(res)

    def analyze_plate(self, image_path: str) -> Dict[str, Any]:
        """Main entry point for analyzing a vehicle image."""
        image = cv2.imread(image_path)
        if image is None: return {"error": "Could not read image"}

        # Handle direct crops (Only truly tiny images are crops)
        if image.shape[0] < 50 or image.shape[1] < 100:
            return self.analyze_crop(image)

        detections = self.detector.detect(image)
        if not detections:
            return self.analyze_crop(image)

        results = []
        for i, det in enumerate(detections):
            # 1. OCR Recognition
            def process_ocr_run(ocr_res):
                noise_words = ["INDIA", "IND"]
                for word in noise_words:
                    if ocr_res.normalized_text.startswith(word):
                        ocr_res.normalized_text = ocr_res.normalized_text[len(word):]
                
                lars_res = resolve_plate_with_lars(ocr_res)
                basic_correction = correct_plate_text(ocr_res)
                
                final_p = basic_correction["corrected_plate"] # Use the strict Indian formatter as primary
                
                res_obj = {
                    "bbox": [int(v) for v in det.bbox],
                    "detection_confidence": float(det.confidence),
                    "original_ocr": basic_correction["original_ocr"],
                    "lars_resolution": lars_res,
                    "basic_correction": basic_correction,
                    "corrected_plate": final_p
                }
                return self._finalize_result(res_obj)

            # Standard Run
            try:
                ocr_res = self.recognizer.recognize(det.plate_image, enhanced_preprocessing=False)
                res1 = process_ocr_run(ocr_res)
                
                # If Risk is HIGH or MEDIUM, re-run with Enhanced Preprocessing (deskew, heavy denoise, contrast)
                if res1['risk'] in ["HIGH_RISK", "MEDIUM_RISK"] or res1['confidence'] < 0.8:
                    ocr_res_enh = self.recognizer.recognize(det.plate_image, enhanced_preprocessing=True)
                    res2 = process_ocr_run(ocr_res_enh)
                    
                    # SELECTION LOGIC: Favor valid State Codes above all
                    s1 = res1["corrected_plate"][:2] in STATE_CODES
                    s2 = res2["corrected_plate"][:2] in STATE_CODES
                    
                    if s1 and not s2:
                        res = res1
                    elif s2 and not s1:
                        res = res2
                    else:
                        # Both valid or both invalid, pick higher confidence
                        res = res1 if res1['confidence'] >= res2['confidence'] else res2
                else:
                    res = res1
                
                results.append(res)
            except Exception:
                continue

        if not results:
            return {"error": "OCR failed for all detections"}
        
        # Select best detection
        best = max(results, key=lambda x: float(str(x["confidence"])))
        return best

def main():
    parser = argparse.ArgumentParser(description="ANPR + LARS System (Research Implementation)")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--plate-model", default="models/plate_detector.pt")
    parser.add_argument("--crnn-model", default="models/crnn_ocr_indian_gpu_v3b.pt")
    args = parser.parse_args()

    system = ANPR_LARS_System(args.plate_model, args.crnn_model)
    result = system.analyze_plate(args.image)

    if "error" in result:
        print(f"Error: {result['error']}")
        return

    print("\n" + "="*40)
    print("      ANPR + LARS INTEGRATED RESULTS")
    print("="*40)
    print(f"Original OCR:    {result['original_ocr']}")
    print(f"LARS Corrected:  {result['corrected_plate']}")
    print(f"Risk Level:      {result['risk']} ({result['lars_score']:.4f})")
    print(f"Confidence:      {result['confidence']:.4f}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
