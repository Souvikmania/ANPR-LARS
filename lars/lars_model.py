import os
import random
import string
import pandas as pd
import numpy as np
import pickle
from typing import Dict, Union
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.isotonic import IsotonicRegression

from lars.feature_extractor import extract_lars_features, AMBIGUOUS_CHARS

STATE_CODES = (
    "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "GA", "GJ", "HP", "HR",
    "JH", "JK", "KA", "KL", "LD", "MH", "ML", "MP", "MZ", "NL", "OD", "PB",
    "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB", "BH",
)

MODEL_PATH = "models/lars_xgb.pkl"
CALIBRATOR_PATH = "models/lars_calibrator.pkl"

def generate_synthetic_plate() -> tuple:
    """
    FIXED: Generate plates with ACTUAL confusion pairs for HIGH-RISK label.
    Returns (plate_string, label) where label=1 means plate contains BOTH sides of a confusion pair.
    """
    from lars.confusion_matrix import CONFUSABLE_PAIRS
    
    template = random.choice(["LLDDLLDDDD", "LLDDLDDDD", "DDLLDDDDL"])
    chars = [random.choice(string.ascii_uppercase if t == 'L' else string.digits) for t in template]
    plate_str = "".join(chars)
    
    # 40% of plates should be HIGH-RISK: contain BOTH sides of a confusion pair
    label = 0
    if random.random() < 0.4:
        # Inject a confusion pair
        pair = random.choice(CONFUSABLE_PAIRS)
        c1, c2 = pair
        
        # Find positions where we can insert both characters
        # For letters, find L positions; for digits, find D positions
        c1_type = 'L' if c1.isalpha() else 'D'
        c2_type = 'L' if c2.isalpha() else 'D'
        
        # Find valid positions for c1
        c1_positions = [i for i, t in enumerate(template) if t == c1_type]
        # Find valid positions for c2
        c2_positions = [i for i, t in enumerate(template) if t == c2_type]
        
        # If both c1 and c2 can be placed in the template
        if c1_positions and c2_positions:
            # Pick random positions
            pos1 = random.choice(c1_positions)
            pos2 = random.choice(c2_positions)
            
            # Insert the confusion pair
            chars[pos1] = c1
            chars[pos2] = c2
            plate_str = "".join(chars)
            label = 1  # This plate now contains a confusion pair
    
    return plate_str, label

def create_dataset(num_samples: int = 200000, output_csv: str = "data/lars_data.csv"):
    """STEP 6: Generate synthetic dataset with CORRECTED labels."""
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    data = []
    for _ in range(num_samples):
        plate, label = generate_synthetic_plate()
        data.append({"plate": plate, "label": label})
    
    df = pd.DataFrame(data)
    
    # Report statistics
    high_risk_count = (df["label"] == 1).sum()
    print(f"\nGenerated {num_samples} plates to {output_csv}")
    print(f"  HIGH-RISK (label=1): {high_risk_count} ({100*high_risk_count/num_samples:.1f}%)")
    print(f"  LOW-RISK (label=0):  {num_samples - high_risk_count} ({100*(num_samples-high_risk_count)/num_samples:.1f}%)")
    
    df.to_csv(output_csv, index=False)
    return df

def train_lars_model(data_csv: str = "data/lars_data.csv"):
    """
    STEP 7 & 8 & 11: Train XGBoost Model, Calibrate, and Evaluate.
    """
    df = pd.read_csv(data_csv)
    
    X = []
    y = df["label"].values
    
    print("Extracting features over dataset...")
    for plate in df["plate"]:
        features = extract_lars_features(str(plate))
        X.append(list(features.values()))
        
    X = np.array(X)
    
    # Train 70%, Val 15%, Test 15%
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # STEP 7: Train XGBoost (n_estimators=500, max_depth=6, learning_rate=0.05)
    print("Training XGBClassifier...")
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=1,
        random_state=42,
        early_stopping_rounds=20
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Base Probabilities
    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs_raw = model.predict_proba(X_test)[:, 1]
    
    # STEP 8: Calibration (Isotonic Regression)
    print("Training Isotonic Regression calibrator...")
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_probs, y_val)
    
    test_probs_cal = calibrator.predict(test_probs_raw)
    test_preds = (test_probs_cal > 0.5).astype(int)
    
    # Save models
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(CALIBRATOR_PATH, "wb") as f:
        pickle.dump(calibrator, f)
        
    # STEP 11: Evaluation
    auc = roc_auc_score(y_test, test_probs_cal)
    f1 = f1_score(y_test, test_preds)
    precision = precision_score(y_test, test_preds)
    recall = recall_score(y_test, test_preds)
    
    print("\n--- LARS Evaluation Metrics (Test Set) ---")
    print(f"AUC-ROC:   {auc:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print("------------------------------------------\n")
    
    return auc, f1


_lars_model = None
_lars_calibrator = None

def _load_models():
    """Lazy load the models."""
    global _lars_model, _lars_calibrator
    if _lars_model is None:
        try:
            with open(MODEL_PATH, "rb") as f:
                _lars_model = pickle.load(f)
            with open(CALIBRATOR_PATH, "rb") as f:
                _lars_calibrator = pickle.load(f)
        except Exception as e:
            pass

def lars_score(plate_string: str, debug: bool = False) -> Dict[str, Union[str, float]]:
    """
    STEP 9: FINAL FUNCTION - Compute risk score for license plate.
    
    Args:
        plate_string: Input license plate text
        debug: If True, print diagnostic information
        
    Returns:
        Dict with keys: plate, lars_score, risk
    """
    # Normalize: uppercase and remove non-alphanumeric
    normalized_plate = "".join([c for c in str(plate_string).upper() if c.isalnum()])
    
    if debug:
        print(f"\n[LARS Debug] Input plate: {plate_string}")
        print(f"[LARS Debug] Normalized plate: {normalized_plate}")
    
    # Extract features
    features = extract_lars_features(normalized_plate)
    X = np.array([list(features.values())])
    
    if debug:
        print(f"[LARS Debug] Extracted features:")
        for key, val in features.items():
            print(f"  {key:20}: {val:.6f}")
    
    # Load models
    _load_models()
    
    if _lars_model is None:
        # Fallback if models not available
        print(f"[WARNING] LARS models not loaded. Using fallback score.")
        score = 0.5  # FIXED: Changed from 0.0 to 0.5 (neutral)
        if debug:
            print(f"[LARS Debug] Models not loaded, using fallback score: {score}")
    else:
        # Get raw probability from model
        # Bypassing broken calibration: Using direct raw prediction
        risk_score = _lars_model.predict_proba(X)[0][1]
        
        if debug:
            print(f"[LARS Debug] Raw model risk probability: {risk_score:.6f}")
        
        score = risk_score
    
    # Determine risk level
    if score >= 0.6:
        risk = "HIGH_RISK"
    elif score >= 0.4:
        risk = "MEDIUM_RISK"
    else:
        risk = "LOW_RISK"
    
    if debug:
        print(f"[LARS Debug] Risk level: {risk}")
    
    return {
        "plate": normalized_plate,
        "lars_score": score,
        "risk": risk
    }

class LARSResult:
    def __init__(self, score, risk):
        self.score = score
        self.risk = risk

def predict_lars_probability(plate_string: str) -> LARSResult:
    """Wrapper to maintain compatibility with post_ocr_correction.py"""
    res = lars_score(plate_string)
    return LARSResult(res["lars_score"], res["risk"])

def generate_lars_dataset_csv(output_csv: str, sample_count: int = 5000):
    """Alias for compatibility with train_lars_system.py"""
    return create_dataset(num_samples=sample_count, output_csv=output_csv)

if __name__ == "__main__":
    df = create_dataset(200000)
    train_lars_model()
