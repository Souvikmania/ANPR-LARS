#!/usr/bin/env python
"""
ANPR-LARS Production System v2.0
Complete command-line interface for license plate recognition and risk assessment
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anpr_lars_interactive import ANPRLARSSystem
from anpr_batch_processor import ANPRLARSBatchProcessor

class ANPRLARSInterface:
    """User-friendly CLI for ANPR-LARS system"""
    
    @staticmethod
    def print_header():
        """Print system header"""
        print("\n" + "="*70)
        print("  🚗 ANPR-LARS SYSTEM v2.0 (Production)")
        print("  License Plate Detection + Risk Assessment")
        print("="*70 + "\n")
    
    @staticmethod
    def single_image_mode(image_path: str, plate_model: str, crnn_model: str, output_json: str = None):
        """Process a single image"""
        ANPRLARSInterface.print_header()
        
        print(f"📷 Processing single image: {image_path}\n")
        
        system = ANPRLARSSystem(plate_model, crnn_model)
        result = system.analyze_image(image_path)
        
        system.print_result(result)
        
        # Export JSON if requested
        if output_json and "error" not in result:
            with open(output_json, 'w') as f:
                # Remove image_path for cleaner JSON
                result_clean = {k: v for k, v in result.items() if k != 'image_path'}
                json.dump(result_clean, f, indent=2)
            print(f"✓ Results saved to {output_json}\n")
    
    @staticmethod
    def batch_mode(image_dir: str, plate_model: str, crnn_model: str, 
                   output_csv: str = None, json_output: str = None, detail: bool = False):
        """Process multiple images from directory"""
        ANPRLARSInterface.print_header()
        
        processor = ANPRLARSBatchProcessor(plate_model, crnn_model)
        processor.process_directory(image_dir, "*.jpg")
        processor.print_summary()
        
        if detail:
            processor.print_detailed_results()
        
        if output_csv:
            processor.export_csv(output_csv)
        
        if json_output:
            with open(json_output, 'w') as f:
                json.dump(processor.results, f, indent=2)
            print(f"✓ JSON results saved to {json_output}\n")
    
    @staticmethod
    def interactive_mode():
        """Interactive mode for user input"""
        ANPRLARSInterface.print_header()
        
        system = ANPRLARSSystem()
        
        while True:
            print("\n📋 Menu:")
            print("  1. Process single image")
            print("  2. Process directory")
            print("  3. Exit")
            
            choice = input("\nEnter choice (1-3): ").strip()
            
            if choice == "1":
                image_path = input("Enter image path: ").strip()
                if Path(image_path).exists():
                    result = system.analyze_image(image_path)
                    system.print_result(result)
                else:
                    print(f"❌ File not found: {image_path}")
            
            elif choice == "2":
                image_dir = input("Enter directory path: ").strip()
                if Path(image_dir).exists():
                    processor = ANPRLARSBatchProcessor()
                    processor.process_directory(image_dir)
                    processor.print_summary()
                else:
                    print(f"❌ Directory not found: {image_dir}")
            
            elif choice == "3":
                print("✓ Goodbye!\n")
                break
            
            else:
                print("❌ Invalid choice")

def main():
    parser = argparse.ArgumentParser(
        description="ANPR-LARS System: License Plate Detection & Risk Assessment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single image
  python anpr_production.py --image car.jpg
  
  # Process directory with batch results
  python anpr_production.py --batch ./images --detail
  
  # Export results to JSON
  python anpr_production.py --image car.jpg --output results.json
  
  # Interactive mode
  python anpr_production.py --interactive
        """
    )
    
    # Input options
    parser.add_argument("--image", help="Path to single image")
    parser.add_argument("--batch", help="Path to directory of images")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    
    # Model options
    parser.add_argument("--plate-model", default="models/plate_detector.pt", 
                       help="YOLO plate detector model path")
    parser.add_argument("--crnn-model", default="models/crnn_ocr_indian_gpu_v3b.pt",
                       help="CRNN OCR model path")
    
    # Output options
    parser.add_argument("--output", "-o", help="Output JSON file (single image mode)")
    parser.add_argument("--csv", help="Output CSV file (batch mode)")
    parser.add_argument("--json-batch", help="Output JSON file (batch mode)")
    parser.add_argument("--detail", action="store_true", help="Print detailed results (batch mode)")
    
    args = parser.parse_args()
    
    # Mode selection
    if args.interactive or (not args.image and not args.batch):
        ANPRLARSInterface.interactive_mode()
    
    elif args.image:
        ANPRLARSInterface.single_image_mode(args.image, args.plate_model, args.crnn_model, args.output)
    
    elif args.batch:
        ANPRLARSInterface.batch_mode(args.batch, args.plate_model, args.crnn_model, 
                                     args.csv, args.json_batch, args.detail)

if __name__ == "__main__":
    main()
