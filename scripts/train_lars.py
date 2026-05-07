import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from lars.lars_model import DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH, train_lars_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the LARS XGBoost model.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-out", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--calibration", choices=["sigmoid", "isotonic", "none"], default="sigmoid")
    args = parser.parse_args()

    calibration = args.calibration if args.calibration != "none" else ""
    artifact = train_lars_model(
        dataset_path=args.dataset,
        model_path=args.model_out,
        calibration=calibration,
    )
    metrics = artifact["metrics"]
    print(f"Saved model to {args.model_out}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"AUC: {metrics['auc']:.4f}")


if __name__ == "__main__":
    main()
