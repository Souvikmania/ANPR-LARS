#!/usr/bin/env python3
"""
Enhanced demo script with visualization.
Shows the complete ANPR-LARS pipeline in action.
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from main_pipeline import ANPRLARSPipeline


def create_demo_image() -> np.ndarray:
    """Create a synthetic demo image for visualization."""
    img = np.ones((480, 640, 3), dtype=np.uint8) * 220
    
    # Add some texture
    cv2.rectangle(img, (50, 100), (590, 380), (100, 100, 100), 2)
    
    # Simulate a license plate region
    cv2.rectangle(img, (200, 180), (440, 240), (255, 255, 255), -1)
    cv2.rectangle(img, (200, 180), (440, 240), (0, 0, 0), 2)
    
    # Add text
    cv2.putText(img, "ANPR-LARS Demo", (220, 420), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    return img


def print_pipeline_steps():
    """Display the pipeline architecture."""
    print("\n" + "="*70)
    print("ANPR-LARS PIPELINE ARCHITECTURE")
    print("="*70)
    print("""
    INPUT IMAGE
         ↓
    [YOLO Plate Detection]
    • Input: Full image (any resolution)
    • Process: YOLOv8 Nano pretrained network
    • Output: License plate bounding boxes + confidence scores
         ↓
    [Plate Cropping & Preprocessing]
    • Resize to 128×32 pixels
    • Convert to grayscale
    • Normalize intensities
         ↓
    [CRNN Character Recognition]
    • Architecture: CNN (5 layers) → BiLSTM (2 layers) → CTC Decoder
    • Input: 128×32 grayscale plate image
    • Output: Character sequence + per-character confidence
    • Character set: A-Z, 0-9 (37 classes)
         ↓
    [LARS Ambiguity Resolution]
    • Compare OCR characters against similarity matrix
    • Ambiguity groups: {O/0/Q/D}, {I/1}, {B/8}, {S/5}, {Z/2}, {A/4}, {G/6}
    • Apply character frequency priors (India, UK, US patterns)
    • Validate against known plate formats
    • Output: Corrected plate string + confidence + risk level
         ↓
    FINAL CORRECTED PLATE
    """)
    print("="*70 + "\n")


def demo_single_image(image_path: str, plate_model: str, crnn_model: str) -> None:
    """Run demo on a single image."""
    print(f"\n{'='*70}")
    print("ANPR-LARS INFERENCE DEMO")
    print(f"{'='*70}")
    print(f"📷 Image: {image_path}")
    
    # Load pipeline
    print("⏳ Loading models...")
    pipeline = ANPRLARSPipeline(
        plate_model_path=plate_model,
        crnn_model_path=crnn_model,
    )
    
    # Process image
    print("🚀 Running inference...")
    results = pipeline.process_image(image_path)
    
    # Display results
    if not results:
        print("❌ No license plates detected")
        return
    
    print(f"✅ Detected {len(results)} license plate(s)\n")
    
    for idx, result in enumerate(results, 1):
        print(f"{'─'*70}")
        print(f"Plate #{idx}")
        print(f"{'─'*70}")
        print(f"📍 Bounding Box:        ({result['bbox'][0]}, {result['bbox'][1]}) → "
              f"({result['bbox'][2]}, {result['bbox'][3]})")
        print(f"🎯 Detection Confidence: {result['detection_confidence']:.4f}")
        print(f"\n📝 OCR Results:")
        print(f"   Raw Prediction:      {result['raw_ocr_prediction']}")
        print(f"   OCR Confidence:      {result['ocr_sequence_confidence']:.4f}")
        print(f"\n✨ LARS Correction:")
        print(f"   Corrected Plate:     {result['lars_corrected_plate']}")
        print(f"   Final Confidence:    {result['final_confidence']:.4f}")
        print(f"\n⚠️  Risk Assessment:")
        
        risk = result['risk_level']
        if risk == "LOW RISK":
            icon = "✅"
        elif risk == "MEDIUM RISK":
            icon = "⚠️ "
        else:
            icon = "❌"
        
        print(f"   {icon} Risk Level: {risk}")
        print(f"   📊 Risk Score (ARS):  {result['risk_score']:.4f}")
        
        # Character-level decisions if available
        if "character_decisions" in result and result["character_decisions"]:
            print(f"\n🔤 Character Decisions:")
            for i, char_decision in enumerate(result["character_decisions"][:5]):  # Show first 5
                print(f"   Pos {i}: {char_decision}")
    
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="ANPR-LARS Pipeline Demo with Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on existing image
  python scripts/demo_enhanced.py --image /path/to/car.jpg
  
  # Create synthetic demo image
  python scripts/demo_enhanced.py --demo
  
  # Use custom models
  python scripts/demo_enhanced.py --image car.jpg --plate-model custom_plate.pt --crnn-model custom_crnn.pt
        """
    )
    parser.add_argument("--image", help="Path to input image")
    parser.add_argument("--demo", action="store_true", help="Run demo with synthetic image")
    parser.add_argument("--plate-model", default="models/plate_detector.pt", help="YOLO plate detector model")
    parser.add_argument("--crnn-model", default="models/crnn_ocr.pt", help="CRNN OCR model")
    parser.add_argument("--save-viz", help="Save visualization to file")
    
    args = parser.parse_args()
    
    # Show architecture
    print_pipeline_steps()
    
    # Determine image to process
    if args.demo:
        print("Creating synthetic demo image...")
        demo_img = create_demo_image()
        image_path = "/tmp/demo_image.jpg"
        cv2.imwrite(image_path, demo_img)
        print(f"Created demo image: {image_path}")
    elif args.image:
        image_path = args.image
        if not os.path.exists(image_path):
            print(f"❌ Error: Image not found: {image_path}")
            return
    else:
        parser.print_help()
        return
    
    # Run demo
    demo_single_image(image_path, args.plate_model, args.crnn_model)


if __name__ == "__main__":
    main()
