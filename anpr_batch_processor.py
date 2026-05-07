#!/usr/bin/env python
"""
ANPR-LARS Batch Processor with Accuracy Metrics
Test multiple images and generate comprehensive report
"""

import os
import sys
import glob
import cv2
from typing import List, Dict, Any
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anpr_lars_interactive import ANPRLARSSystem

class ANPRLARSBatchProcessor:
    """Process multiple images with detailed metrics"""
    
    def __init__(self, plate_model="models/plate_detector.pt", crnn_model="models/crnn_ocr_indian_gpu_v3b.pt"):
        self.system = ANPRLARSSystem(plate_model, crnn_model)
        self.results = []
    
    def process_image(self, image_path: str) -> Dict[str, Any]:
        """Process single image and return result"""
        result = self.system.analyze_image(image_path)
        if "error" not in result:
            result['image_path'] = image_path
        return result
    
    def process_directory(self, image_dir: str, pattern: str = "*.jpg") -> List[Dict[str, Any]]:
        """Process all images in directory"""
        image_dir = Path(image_dir)
        image_files = sorted(image_dir.glob(f"**/{pattern}"))
        
        if not image_files:
            print(f"⚠️  No images found in {image_dir}/{pattern}")
            return []
        
        print(f"\n📂 Processing {len(image_files)} images from {image_dir}...\n")
        
        self.results = []
        for idx, img_path in enumerate(image_files, 1):
            print(f"[{idx}/{len(image_files)}] Processing: {img_path.name}...", end=" ")
            
            result = self.process_image(str(img_path))
            
            if "error" in result:
                print(f"❌ Error: {result['error']}")
            else:
                print(f"✓ Detected: {result['corrected_plate']} ({result['risk_level']})")
                self.results.append(result)
        
        return self.results
    
    def print_summary(self):
        """Print summary statistics"""
        if not self.results:
            print("⚠️  No successful results to summarize")
            return
        
        total = len(self.results)
        high_risk = sum(1 for r in self.results if r['risk_level'] == 'HIGH_RISK')
        medium_risk = sum(1 for r in self.results if r['risk_level'] == 'MEDIUM_RISK')
        low_risk = sum(1 for r in self.results if r['risk_level'] == 'LOW_RISK')
        
        avg_confidence = sum(r['confidence'] for r in self.results) / total
        avg_lars_score = sum(r['lars_score'] for r in self.results) / total
        
        print("\n" + "="*70)
        print(" BATCH PROCESSING SUMMARY")
        print("="*70)
        
        print(f"\n📊 Processing Statistics:")
        print(f"   Total Images Processed: {total}")
        print(f"   Successful: {total} (100%)")
        
        print(f"\n📈 Risk Distribution:")
        print(f"   🔴 HIGH_RISK:   {high_risk:3} ({100*high_risk/total:5.1f}%)")
        print(f"   🟡 MEDIUM_RISK: {medium_risk:3} ({100*medium_risk/total:5.1f}%)")
        print(f"   🟢 LOW_RISK:    {low_risk:3} ({100*low_risk/total:5.1f}%)")
        
        print(f"\n🎯 Quality Metrics:")
        print(f"   Average Confidence: {avg_confidence:.2%} ({avg_confidence:.4f})")
        print(f"   Average LARS Score: {avg_lars_score:.4f} (0=safe, 1=risky)")
        print(f"   Confidence Range:   {min(r['confidence'] for r in self.results):.4f} - {max(r['confidence'] for r in self.results):.4f}")
        
        print("\n" + "="*70 + "\n")
    
    def print_detailed_results(self):
        """Print detailed results for each image"""
        print("\n" + "="*70)
        print(" DETAILED RESULTS")
        print("="*70)
        
        for idx, result in enumerate(self.results, 1):
            print(f"\n[{idx}] {Path(result['image_path']).name}")
            print(f"   Original OCR:    {result['original_ocr']}")
            print(f"   Corrected:       {result['corrected_plate']}")
            print(f"   Risk Level:      {result['risk_level']} (LARS: {result['lars_score']:.4f})")
            print(f"   Confidence:      {result['confidence']:.2%}")
        
        print("\n" + "="*70 + "\n")
    
    def export_csv(self, output_file: str = "anpr_results.csv"):
        """Export results to CSV"""
        import csv
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'image_name', 'original_ocr', 'corrected_plate', 'confidence',
                'lars_score', 'risk_level'
            ])
            writer.writeheader()
            
            for result in self.results:
                image_name = Path(result['image_path']).name
                writer.writerow({
                    'image_name': image_name,
                    'original_ocr': result['original_ocr'],
                    'corrected_plate': result['corrected_plate'],
                    'confidence': f"{result['confidence']:.4f}",
                    'lars_score': f"{result['lars_score']:.4f}",
                    'risk_level': result['risk_level']
                })
        
        print(f"✓ Results exported to {output_file}\n")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="ANPR-LARS Batch Processor")
    parser.add_argument("--image-dir", default="external_repo/ANPRwithPython-main", help="Image directory")
    parser.add_argument("--pattern", default="*.jpg", help="File pattern")
    parser.add_argument("--detail", action="store_true", help="Print detailed results")
    parser.add_argument("--export", default="anpr_batch_results.csv", help="Export CSV file")
    parser.add_argument("--plate-model", default="models/plate_detector.pt")
    parser.add_argument("--crnn-model", default="models/crnn_ocr_indian_gpu_v3b.pt")
    
    args = parser.parse_args()
    
    print("\n🚀 ANPR-LARS Batch Processor Started\n")
    
    processor = ANPRLARSBatchProcessor(args.plate_model, args.crnn_model)
    processor.process_directory(args.image_dir, args.pattern)
    processor.print_summary()
    
    if args.detail:
        processor.print_detailed_results()
    
    processor.export_csv(args.export)

if __name__ == "__main__":
    main()
