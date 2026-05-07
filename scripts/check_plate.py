import sys
import os

# Ensure project root is in path
sys.path.append(os.getcwd())

import argparse
from lars.lars_scoring import LARSGradientBoostingModel, extract_lars_features

def main():
    parser = argparse.ArgumentParser(description="Check LARS risk score for a given plate string.")
    parser.add_argument("plate", type=str, help="Plate string to check (e.g., MH12DE1433)")
    args = parser.parse_args()

    # Load model
    model = LARSGradientBoostingModel()
    
    # Compute score
    risk_score = model.predict_risk_score(args.plate)
    
    # Extract features for details
    features = extract_lars_features(args.plate)
    
    # Flag
    risk_flag = "HIGH_RISK" if risk_score > 0.55 else "LOW_RISK"

    print("\n" + "="*40)
    print(" LARS AMBIGUITY REPORT")
    print("="*40)
    print(f"Detected Plate: {args.plate}")
    print("\nFeature Vector:")
    for k, v in features.items():
        print(f"  {k:18}: {v:.4f}")
    
    print(f"\nLARS Score:           {risk_score:.4f}")
    print(f"Risk Flag:            {risk_flag}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
