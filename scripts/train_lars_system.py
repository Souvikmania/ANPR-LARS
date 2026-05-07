import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lars.lars_model import generate_lars_dataset_csv
from lars.lars_scoring import LARSGradientBoostingModel

def train():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset_path = os.path.join(project_root, "data", "lars_dataset.csv")
    model_path = os.path.join(project_root, "models", "lars_model.pkl")

    # 1. Generate LARS Dataset (30,000 samples with ambiguity injection as per Step 3)
    # LARS features now include Entropy, Alpha Mean, etc.
    print(f"[*] Generating synthetic LARS dataset (5,000 samples)...")
    generate_lars_dataset_csv(dataset_path, sample_count=5000)

    # 2. Train XGBoost Model (n=500, depth=6, lr=0.05 as per Step 7)
    print(f"[*] Training LARS XGBoost model (STRICT RESEARCH PARAMS)...")
    trainer = LARSGradientBoostingModel(model_path=model_path)
    metrics = trainer.train(dataset_path)
    
    print("\n" + "="*40)
    print("      LARS MODEL TRAINING COMPLETE")
    print("="*40)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"AUC:       {metrics['auc']:.4f}")
    print(f"Model:     {model_path}")
    print("="*40 + "\n")

if __name__ == "__main__":
    train()
