import argparse
import os
import shutil

import yaml

def _resolve_workspace_root() -> str:
    candidates = [
        r"C:\Users\souvi\Downloads\ANPR-LARS",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        os.getcwd(),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


PROJECT_ROOT = _resolve_workspace_root()
os.environ["YOLO_CONFIG_DIR"] = os.path.join(PROJECT_ROOT, ".ultralytics")
from ultralytics import YOLO


def create_dataset_yaml(data_dir: str, yaml_path: str) -> str:
    dataset_config = {
        "path": os.path.abspath(data_dir),
        "train": "train/images",
        "val": "valid/images",
        "nc": 1,
        "names": ["license_plate"],
    }

    with open(yaml_path, "w", encoding="utf-8") as handle:
        yaml.dump(dataset_config, handle, default_flow_style=False)

    return yaml_path


def train_plate_detector(data_yaml_path: str, epochs: int = 50, imgsz: int = 640, batch: int = 8, device: str = "0"):
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        optimizer="AdamW",
        project="runs/detect",
        name="plate_detection",
        exist_ok=True,
        device=device,
    )

    os.makedirs("models", exist_ok=True)
    best_weights_path = os.path.join("runs", "detect", "plate_detection", "weights", "best.pt")
    model_export_path = os.path.join("models", "plate_detector.pt")

    if not os.path.exists(best_weights_path):
        raise FileNotFoundError("YOLO training completed but best.pt was not found in runs/detect/plate_detection/weights.")

    shutil.copy(best_weights_path, model_export_path)
    print(f"Saved trained detector to {model_export_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO license plate detector")
    parser.add_argument("--data-dir", default="dataset", help="Dataset root containing train/ and valid/")
    parser.add_argument("--yaml-path", default="plate_dataset.yaml", help="Output path for generated YOLO dataset YAML")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="GPU id such as 0, or cpu")
    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    yaml_path = create_dataset_yaml(args.data_dir, args.yaml_path)
    train_plate_detector(
        data_yaml_path=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()
