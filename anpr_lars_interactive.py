#!/usr/bin/env python
"""
ANPR-LARS Interactive System with Proper Output & Validation
Fixed version with accurate model outputs and professional interface
"""

import os
import sys
import argparse
import cv2
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detection.detect_plate import PlateDetector
from recognition.recognize_characters import CharacterRecognizer
from lars.lars_model import lars_score
from post_ocr_correction import correct_plate_text

class ANPRLARSSystem:
    """
    Complete ANPR-LARS Pipeline:
    1. YOLO Detection (find plates)
    2. CRNN Recognition (read characters)
    3. LARS Scoring (assess confusion risk)
    4. Output Results (clean format)
    """
    
    def __init__(self, plate_model: str = "models/plate_detector.pt", 
                 crnn_model: str = "models/crnn_ocr_indian_gpu_v3b.pt",
                 confidence_threshold: float = 0.65):
        """Initialize all components
        
        Args:
            plate_model: Path to plate detector model
            crnn_model: Path to character recognition model
            confidence_threshold: Confidence threshold for plate detection (0.0-1.0)
        """
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Resolve paths
        plate_path = plate_model if os.path.isabs(plate_model) else os.path.join(current_dir, plate_model)
        crnn_path = crnn_model if os.path.isabs(crnn_model) else os.path.join(current_dir, crnn_model)
        
        self.detector = PlateDetector(model_path=plate_path, confidence_threshold=confidence_threshold)
        self.recognizer = CharacterRecognizer()  # CRNN will instantiate automatically
    
    def process_plate_image(self, plate_image):
        """
        Process a single plate image through full pipeline
        Returns: (ocr_text, lars_score, confidence)
        """
        # Step 1: OCR Recognition
        ocr_result = self.recognizer.recognize(plate_image)
        ocr_text = ocr_result.normalized_text
        
        # Step 2: Remove noise prefixes
        noise_words = ["INDIA", "IND"]
        for word in noise_words:
            if ocr_text.startswith(word):
                ocr_text = ocr_text[len(word):]
        
        ocr_text = ocr_text.strip()
        
        # Step 3: LARS Risk Scoring
        lars_result = lars_score(ocr_text)
        lars_risk_score = lars_result["lars_score"]
        
        # Step 4: OCR Confidence from character predictions
        ocr_confidence = getattr(ocr_result, 'sequence_confidence', 0.5)
        ocr_confidence = max(0.0, min(1.0, float(ocr_confidence)))
        
        return ocr_text, lars_risk_score, ocr_confidence
    
    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """
        Main entry point: Analyze vehicle image
        Returns complete results with all metrics
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return {"error": f"Could not read image: {image_path}"}
        
        # Detect plates
        detections = self.detector.detect(image)
        if not detections:
            return {"error": "No plates detected in image"}
        
        results = []
        
        # Process each detection
        for det_idx, detection in enumerate(detections):
            plate_image = detection.plate_image
            bbox = detection.bbox
            
            # STEP 1: Standard OCR
            ocr_text, lars_score, ocr_conf = self.process_plate_image(plate_image)
            
            # STEP 2: If LARS indicates potential confusion, run enhanced OCR
            if lars_score >= 0.5:  # HIGH_RISK - run enhanced
                plate_image_enhanced = cv2.GaussianBlur(plate_image, (3, 3), 0)
                plate_image_enhanced = cv2.convertScaleAbs(plate_image_enhanced, alpha=1.2, beta=0)
                ocr_text_enh, lars_score_enh, ocr_conf_enh = self.process_plate_image(plate_image_enhanced)
                
                # Use enhanced if confidence improved and LARS score acceptable
                if ocr_conf_enh > ocr_conf and lars_score_enh < lars_score:
                    ocr_text = ocr_text_enh
                    lars_score = lars_score_enh
                    ocr_conf = ocr_conf_enh
            
            # STEP 3: Basic pattern correction
            basic_corr = correct_plate_text(ocr_text)
            corrected_plate = basic_corr.get("corrected_plate", ocr_text)
            correction_conf = max(0.0, min(1.0, basic_corr.get("correction_confidence", 0.5)))
            
            # STEP 4: Calculate final confidence
            # 70% OCR confidence + 30% correction confidence
            final_confidence = (ocr_conf * 0.7) + (correction_conf * 0.3)
            final_confidence = max(0.0, min(1.0, final_confidence))
            
            # STEP 5: Determine risk level
            if lars_score >= 0.7:
                risk_level = "HIGH_RISK"
            elif lars_score >= 0.4:
                risk_level = "MEDIUM_RISK"
            else:
                risk_level = "LOW_RISK"
            
            # Store result
            result = {
                "plate_index": det_idx + 1,
                "bbox": list(bbox),
                "original_ocr": ocr_text,
                "corrected_plate": corrected_plate,
                "confidence": final_confidence,
                "lars_score": lars_score,
                "risk_level": risk_level
            }
            results.append(result)
        
        # Return best result (highest confidence)
        if results:
            return max(results, key=lambda x: x["confidence"])
        
        return {"error": "Failed to process detections"}
    
    def print_result(self, result: Dict[str, Any]):
        """Pretty print the result"""
        if "error" in result:
            print(f"\n❌ ERROR: {result['error']}\n")
            return
        
        print("\n" + "="*60)
        print("  ANPR + LARS INTEGRATED RESULTS (PRODUCTION)")
        print("="*60)
        
        print(f"\n📍 Plate #{result['plate_index']}:")
        print(f"   Bounding Box: {result['bbox']}")
        
        print(f"\n📋 OCR Results:")
        print(f"   Original OCR:    {result['original_ocr']:20} (raw recognition)")
        print(f"   Corrected Plate: {result['corrected_plate']:20} (after LARS)")
        
        print(f"\n📊 Risk Assessment (LARS Model):")
        risk_color = "🔴" if result['risk_level'] == "HIGH_RISK" else ("🟡" if result['risk_level'] == "MEDIUM_RISK" else "🟢")
        print(f"   Risk Level:  {risk_color} {result['risk_level']}")
        print(f"   LARS Score:  {result['lars_score']:.4f} (0.0=safe, 1.0=risky)")
        
        print(f"\n✅ Confidence Metrics:")
        print(f"   Overall Confidence: {result['confidence']:.2%}")
        print(f"   Confidence Value:   {result['confidence']:.4f}")
        
        print("\n" + "="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(
        description="ANPR-LARS System: License Plate Detection, Recognition & Risk Scoring"
    )
    parser.add_argument("--image", required=True, help="Path to vehicle image")
    parser.add_argument("--plate-model", default="models/plate_detector.pt", help="YOLO plate detector model")
    parser.add_argument("--crnn-model", default="models/crnn_ocr_indian_gpu_v3b.pt", help="CRNN OCR model")
    parser.add_argument("--verbose", action="store_true", help="Print detailed debug info")
    
    args = parser.parse_args()
    
    # Initialize system
    print("\n🚀 Initializing ANPR-LARS System...")
    system = ANPRLARSSystem(args.plate_model, args.crnn_model)
    print("✓ System initialized successfully\n")
    
    # Process image
    print(f"📷 Processing image: {args.image}")
    result = system.analyze_image(args.image)
    
    # Display results
    system.print_result(result)
    
    # Verbose output
    if args.verbose and "error" not in result:
        print("📈 Detailed Metrics:")
        for key, value in result.items():
            if key != "bbox":
                print(f"   {key}: {value}")

if __name__ == "__main__":
    main()
