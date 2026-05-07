import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from training.synthetic_plate_dataset import export_synthetic_plate_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic Indian OCR train/val/test splits.")
    parser.add_argument("--output-root", default=os.path.join("dataset", "indian_ocr"))
    parser.add_argument("--train-count", type=int, default=12000)
    parser.add_argument("--val-count", type=int, default=1500)
    parser.add_argument("--test-count", type=int, default=1500)
    args = parser.parse_args()

    export_synthetic_plate_split(os.path.join(args.output_root, "train"), args.train_count, seed=42)
    export_synthetic_plate_split(os.path.join(args.output_root, "val"), args.val_count, seed=43)
    export_synthetic_plate_split(os.path.join(args.output_root, "test"), args.test_count, seed=44)
    print(f"Built synthetic Indian OCR dataset at {args.output_root}")


if __name__ == "__main__":
    main()
