import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from lars.lars_model import DEFAULT_DATASET_PATH, generate_lars_dataset_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic LARS dataset.")
    parser.add_argument("--output", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = generate_lars_dataset_csv(output_path=args.output, sample_count=args.samples, seed=args.seed)
    print(f"Generated {len(dataset)} rows at {args.output}")


if __name__ == "__main__":
    main()
