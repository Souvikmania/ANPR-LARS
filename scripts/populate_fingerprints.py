"""
populate_fingerprints.py
------------------------
Populates the plate fingerprint database with ResNet50 embeddings
extracted from a directory of genuine plate-crop images.

Image Filename Convention:
    <PLATE_STRING>_<index>.jpg
    e.g. MH12DE1433_001.jpg, MH12DE1433_002.jpg, KA01AB1234_0.jpg

Usage:
    python scripts/populate_fingerprints.py \
        --input-dir /path/to/genuine_plate_crops \
        --db-path database/plate_database.json
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
from tqdm import tqdm

from fingerprint.fingerprint_extractor import FingerprintExtractor
from database.fingerprint_db import FingerprintDatabase


def populate(input_dir: str, db_path: str):
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"[ERROR] Directory not found: {input_dir}")
        sys.exit(1)

    extractor = FingerprintExtractor()
    db = FingerprintDatabase(db_path=db_path)

    image_files = sorted(
        list(input_path.glob("*.jpg")) +
        list(input_path.glob("*.png")) +
        list(input_path.glob("*.jpeg"))
    )

    if not image_files:
        print(f"[WARNING] No images found in: {input_dir}")
        return

    print(f"[*] Found {len(image_files)} images. Extracting fingerprints...")

    success = 0
    skipped = 0

    for img_path in tqdm(image_files, desc="Populating DB"):
        stem = img_path.stem  # e.g. MH12DE1433_001
        parts = stem.rsplit("_", 1)
        plate_number = parts[0].upper()

        if not plate_number or not plate_number.isalnum():
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue

        try:
            fingerprint = extractor.extract_fingerprint(img)
            db.add_fingerprint(plate_number, fingerprint)
            success += 1
        except Exception as e:
            print(f"[WARN] Failed on {img_path.name}: {e}")
            skipped += 1

    print(f"\n{'='*50}")
    print(f"  FINGERPRINT POPULATION COMPLETE")
    print(f"{'='*50}")
    print(f"  Registered : {success} entries")
    print(f"  Skipped    : {skipped} entries")
    print(f"  Database   : {db_path}")
    print(f"  Total keys : {len(db.database)} unique plates")
    print(f"{'='*50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Populate fingerprint database from plate crop images."
    )
    parser.add_argument(
        "--input-dir", required=True,
        help="Directory of genuine plate crop images (filename = plate_string_index.jpg)"
    )
    parser.add_argument(
        "--db-path", default="database/plate_database.json",
        help="Path to fingerprint database JSON file"
    )
    args = parser.parse_args()
    populate(args.input_dir, args.db_path)
