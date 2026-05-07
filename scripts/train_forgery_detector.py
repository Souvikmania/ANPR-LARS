"""
train_forgery_detector.py
--------------------------
Trains the ForgeryDetectorModel (MLP binary classifier) on labeled
genuine vs. forged plate crop images using their ResNet50 fingerprints.

Dataset Structure:
    genuine-dir/   → images of real, genuine license plates
    forged-dir/    → images of forged / cloned / printed plates

Usage:
    python scripts/train_forgery_detector.py \
        --genuine-dir dataset/genuine_plates \
        --forged-dir  dataset/forged_plates \
        --epochs 20 \
        --save-path models/forgery_detector.pt
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm

from fingerprint.fingerprint_extractor import FingerprintExtractor
from fingerprint.forgery_detector import ForgeryDetectorModel


def load_images_from_dir(directory: Path, label: int, extractor: FingerprintExtractor):
    """Extract fingerprints from all images in a directory."""
    images = sorted(
        list(directory.glob("*.jpg")) +
        list(directory.glob("*.png")) +
        list(directory.glob("*.jpeg"))
    )
    X, y = [], []
    print(f"  Loading {len(images)} images from {directory.name}/  (label={label})")
    for img_path in tqdm(images, desc=directory.name, leave=False):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        try:
            fp = extractor.extract_fingerprint(img)
            X.append(fp)
            y.append(label)
        except Exception as e:
            print(f"  [WARN] Skipping {img_path.name}: {e}")

    return X, y


def train_forgery_detector(genuine_dir: str, forged_dir: str, epochs: int, save_path: str):
    print("[*] Initializing Fingerprint Extractor (ResNet50)...")
    extractor = FingerprintExtractor()

    genuine_path = Path(genuine_dir)
    forged_path = Path(forged_dir)

    if not genuine_path.exists():
        print(f"[ERROR] Genuine directory not found: {genuine_dir}")
        sys.exit(1)
    if not forged_path.exists():
        print(f"[ERROR] Forged directory not found: {forged_dir}")
        sys.exit(1)

    print("\n[*] Extracting fingerprints from both classes...")
    X_genuine, y_genuine = load_images_from_dir(genuine_path, label=0, extractor=extractor)
    X_forged,  y_forged  = load_images_from_dir(forged_path,  label=1, extractor=extractor)

    X = np.array(X_genuine + X_forged, dtype=np.float32)
    y = np.array(y_genuine + y_forged, dtype=np.float32)

    if len(X) == 0:
        print("[ERROR] No data loaded. Check image directories and content.")
        sys.exit(1)

    print(f"\n  Genuine samples : {len(X_genuine)}")
    print(f"  Forged  samples : {len(X_forged)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Training on: {device}")

    model = ForgeryDetectorModel(input_size=X.shape[1])
    model.to(device)

    optimizer = Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    criterion = nn.BCELoss()

    # Tensors
    X_tr = torch.from_numpy(X_train)
    y_tr = torch.from_numpy(y_train).unsqueeze(1)
    X_te = torch.from_numpy(X_test)
    y_te = torch.from_numpy(y_test).unsqueeze(1)

    print(f"\n[*] Starting training for {epochs} epochs...")
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(X_tr.to(device))
        loss = criterion(pred, y_tr.to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_te.to(device))
            val_loss = criterion(val_pred, y_te.to(device)).item()
            val_labels = (val_pred.cpu().numpy() > 0.5).astype(int).flatten()
            val_acc = accuracy_score(y_test, val_labels)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"  Epoch {epoch:3d}/{epochs}  |  Train Loss: {loss.item():.4f}  |  Val Loss: {val_loss:.4f}  |  Val Acc: {val_acc:.4f}")

    # Restore best model, final eval
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_preds_raw = model(X_te.to(device)).cpu().numpy().flatten()
        final_preds = (final_preds_raw > 0.5).astype(int)

    acc  = accuracy_score(y_test, final_preds)
    f1   = f1_score(y_test, final_preds, zero_division=0)
    try:
        auc = roc_auc_score(y_test, final_preds_raw)
    except ValueError:
        auc = 0.5

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(best_state, save_path)

    print(f"\n{'='*50}")
    print(f"  FORGERY DETECTOR TRAINING COMPLETE")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  AUC       : {auc:.4f}")
    print(f"  Saved to  : {save_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the ForgeryDetector MLP on genuine vs. forged plate images."
    )
    parser.add_argument("--genuine-dir", required=True, help="Directory of authentic plate crops")
    parser.add_argument("--forged-dir",  required=True, help="Directory of forged plate crops")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    parser.add_argument("--save-path", default="models/forgery_detector.pt", help="Output model path")
    args = parser.parse_args()

    train_forgery_detector(
        genuine_dir=args.genuine_dir,
        forged_dir=args.forged_dir,
        epochs=args.epochs,
        save_path=args.save_path
    )
