import os
import sys
from lars.lars_model import lars_score, train_lars_model, MODEL_PATH

class LARSGradientBoostingModel:
    """Wrapper class for the XGBoost model as expected by main_orchestrator.py"""
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None
        # Lazy loading happens in lars_model.py
        
    def train(self, dataset_path):
        """Train the model and return metrics"""
        auc, f1 = train_lars_model(data_csv=dataset_path)
        # Dummy accuracy for reporting
        return {"accuracy": (auc + f1) / 2, "f1_score": f1, "auc": auc}

def resolve_plate_with_lars(ocr_result):
    """
    Main resolution logic for main.py.
    Calculates ambiguity risk score (ARS) and returns corrected plate.
    """
    # support both objects and strings
    text = ocr_result.normalized_text if hasattr(ocr_result, "normalized_text") else str(ocr_result)
    res = lars_score(text)
    
    # Match the schema expected in main.py _finalize_result
    # res has: plate, lars_score (risk), risk (level)
    return {
        "corrected_plate": res["plate"],
        "lars_score": res["lars_score"],
        "confidence": 1.0 - res["lars_score"], # 1 - risk
        "risk": {
            "ars": res["lars_score"],
            "risk_level": res["risk"]
        }
    }

def resolve_best_candidate(raw_text, candidates, model=None):
    """
    Interface for main_orchestrator.py.
    Picks candidate with lowest ambiguity risk.
    """
    # If no candidates provided, score the original
    texts = candidates if candidates else [raw_text]
    
    scored_results = []
    for t in texts:
        scored_results.append(lars_score(t))
        
    # Minimize risk score
    best = min(scored_results, key=lambda x: x["lars_score"])
    
    return {
        "best_plate": best["plate"],
        "lars_score": best["lars_score"],
        "risk": best["risk"]
    }
