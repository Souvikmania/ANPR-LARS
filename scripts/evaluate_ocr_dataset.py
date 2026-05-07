import argparse
import os
import sys
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from post_ocr_correction import correct_plate_text
from recognition.recognize_characters import CharacterRecognizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR exact-match and character accuracy.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--csv-out", default="evaluation_ocr.csv")
    parser.add_argument("--inference-profile", choices=["default", "fast_eval"], default="default")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    files = sorted([path for path in data_dir.iterdir() if path.is_file()])
    recognizer = CharacterRecognizer(model_path=args.model, inference_profile=args.inference_profile)
    rows = []

    for idx, path in enumerate(files, start=1):
        ground_truth = path.stem.split("_")[0].upper()
        image = cv2.imread(str(path))
        if image is None:
            rows.append({
                "file": path.name,
                "ground_truth": ground_truth,
                "original_ocr": "",
                "corrected_plate": "",
                "ocr_match": False,
                "corrected_match": False,
            })
            continue

        ocr_res = recognizer.recognize(image)
        corrected = correct_plate_text(ocr_res, ocr_res.sequence_confidence)
        original_ocr = "".join(c for c in (ocr_res.normalized_text or "").upper() if c.isalnum())
        corrected_plate = "".join(c for c in corrected["corrected_plate"].upper() if c.isalnum())
        rows.append({
            "file": path.name,
            "ground_truth": ground_truth,
            "original_ocr": original_ocr,
            "corrected_plate": corrected_plate,
            "ocr_match": original_ocr == ground_truth,
            "corrected_match": corrected_plate == ground_truth,
        })
        if idx % 100 == 0:
            print(f"processed {idx}/{len(files)}")

    report = pd.DataFrame(rows)
    report.to_csv(args.csv_out, index=False)

    ocr_exact = report["ocr_match"].mean() * 100.0
    corrected_exact = report["corrected_match"].mean() * 100.0

    char_total = 0
    ocr_char_correct = 0
    corrected_char_correct = 0
    for _, row in report.iterrows():
        gt = str(row["ground_truth"]) if pd.notna(row["ground_truth"]) else ""
        original = str(row["original_ocr"]) if pd.notna(row["original_ocr"]) else ""
        corrected = str(row["corrected_plate"]) if pd.notna(row["corrected_plate"]) else ""

        matcher = SequenceMatcher(None, gt, original)
        for tag, i1, i2, _, _ in matcher.get_opcodes():
            if tag == "equal":
                ocr_char_correct += (i2 - i1)

        matcher = SequenceMatcher(None, gt, corrected)
        for tag, i1, i2, _, _ in matcher.get_opcodes():
            if tag == "equal":
                corrected_char_correct += (i2 - i1)

        char_total += len(gt)

    print(f"OCR exact-match accuracy: {ocr_exact:.2f}%")
    print(f"Corrected exact-match accuracy: {corrected_exact:.2f}%")
    print(f"OCR character accuracy: {100.0 * ocr_char_correct / max(char_total, 1):.2f}%")
    print(f"Corrected character accuracy: {100.0 * corrected_char_correct / max(char_total, 1):.2f}%")


if __name__ == "__main__":
    main()
