import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from post_ocr_correction import correct_plate_text
from lars.feature_extractor import normalize_plate_string

def test_recovery():
    test_ocr = "RHTZDE143"
    print(f"[*] Testing Recovery for OCR: {test_ocr}")
    
    result = correct_plate_text(test_ocr)
    
    print("\n" + "="*40)
    print("      PLATE RECOVERY TEST")
    print("="*40)
    print(f"Original Input:    {test_ocr}")
    print(f"Corrected Output:  {result['corrected_plate']}")
    print(f"LARS Score (r):    {result['lars_score']:.4f}")
    print(f"Risk Flag:         {result['risk']}")
    print("="*40 + "\n")

    if result['corrected_plate'].startswith("MH12") and "143" in result['corrected_plate']:
        print("[SUCCESS] Recovered candidate starting with MH12.")
    else:
        print("[FAIL] Did not recover MH12 pattern.")

if __name__ == "__main__":
    test_recovery()
