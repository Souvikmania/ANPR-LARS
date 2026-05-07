import os
import sys
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader

# Ensure the training package can be imported when running this script directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from recognition.crnn_model import CHAR_LIST, CRNN, NUM_CLASSES
from training.dataset_loader import CRNNDataset, collate_fn_crnn
from training.augmentation import get_training_augmentations
from training.synthetic_plate_dataset import SyntheticPlateDataset

def train_crnn_model(train_loader, val_loader=None, epochs=50, lr=0.001, save_path='models/crnn_ocr.pt', resume_path=None):
    """Train loop for the CRNN character recognition model using CTC loss.

    Args:
        train_loader: DataLoader for training.
        val_loader: Optional DataLoader for validation; if provided, the best model will be saved based on val loss.
        epochs: Number of epochs.
        lr: Learning rate.
        save_path: Path to save the best model weights.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    use_amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    
    model = CRNN(num_classes=NUM_CLASSES)
    if resume_path and os.path.exists(resume_path):
        try:
            state_dict = torch.load(resume_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded initial weights from {resume_path}")
        except Exception as exc:
            print(f"Warning: could not load resume weights from {resume_path}: {exc}")
    model.to(device)
    
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5) # Added weight decay
    
    # Scheduler to reduce LR when validation loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_loss = float('inf')
    epochs_since_improvement = 0
    patience = 15 # Early stopping patience
    
    from tqdm import tqdm
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        train_iter = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (images, targets, target_lengths, _) in enumerate(train_iter):
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(images)  # (T, B, C)
            
            if torch.isnan(preds).any():
                print(f"NaN in model output preds at batch {batch_idx}")
                print(f"images max: {images.max().item()}, min: {images.min().item()}")
                continue
            
            T, B, C = preds.size()
            
            # Predict lengths config
            pred_lengths = torch.full(size=(B,), fill_value=T, dtype=torch.long).to(device)
            
            # Clip logits to avoid extreme values / infs before log-softmax
            preds = torch.clamp(preds, min=-50.0, max=50.0)

            # Log Softmax
            preds_log_softmax = nn.functional.log_softmax(preds.float(), dim=2)
            
            if torch.isnan(preds_log_softmax).any() or torch.isinf(preds_log_softmax).any():
                print(f"NaN/Inf in preds_log_softmax at batch {batch_idx}")
                print(f"preds max: {preds.max().item()}, min: {preds.min().item()}")
                continue
            
            # CTC Loss
            loss = criterion(preds_log_softmax, targets, pred_lengths, target_lengths)
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"NaN/Inf loss at batch {batch_idx}")
                print(f"targets: {targets}")
                print(f"target_lengths: {target_lengths}")
                print(f"pred_lengths: {pred_lengths}")
                continue
            
            # Backward
            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

            scaler.step(optimizer)
            scaler.update()

            # Detect parameter corruption (NaN / Inf) and stop early
            params_ok = True
            for p in model.parameters():
                if p is not None and (torch.isnan(p).any() or torch.isinf(p).any()):
                    params_ok = False
                    break
            if not params_ok:
                print(f"NaN/Inf detected in model parameters after batch {batch_idx}. Stopping training.")
                return

            epoch_loss += loss.item()
        
        avg_train_loss = epoch_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}")
        
        # Validation
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for images, targets, target_lengths, _ in val_loader:
                    images = images.to(device)
                    targets = targets.to(device)
                    target_lengths = target_lengths.to(device)

                    with torch.amp.autocast("cuda", enabled=use_amp):
                        preds = model(images)
                    T, B, C = preds.size()
                    pred_lengths = torch.full(size=(B,), fill_value=T, dtype=torch.long).to(device)
                    preds = torch.clamp(preds, min=-50.0, max=50.0)
                    preds_log_softmax = nn.functional.log_softmax(preds.float(), dim=2)

                    if torch.isnan(preds_log_softmax).any() or torch.isinf(preds_log_softmax).any():
                        continue

                    loss = criterion(preds_log_softmax, targets, pred_lengths, target_lengths)
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue

                    val_loss += loss.item()
                    val_batches += 1

            if val_batches > 0:
                avg_val_loss = val_loss / val_batches
            else:
                avg_val_loss = float('nan')

            print(f"Epoch [{epoch+1}/{epochs}], Val Loss: {avg_val_loss:.4f} (based on {val_batches}/{len(val_loader)} batches)")

            # Save best model and handle Early Stopping / Scheduling
            if not torch.isnan(torch.tensor(avg_val_loss)):
                scheduler.step(avg_val_loss)
                
                if avg_val_loss < best_loss:
                    best_loss = avg_val_loss
                    torch.save(model.state_dict(), save_path)
                    print(f"Best model updated (val loss {best_loss:.4f}) -> {save_path}")
                    epochs_since_improvement = 0
                else:
                    epochs_since_improvement += 1
                    
                if epochs_since_improvement >= patience:
                    print(f"Early stopping triggered after {epoch+1} epochs.")
                    break
        else:
            # If no validation, save at end of training
            if epoch == epochs - 1:
                torch.save(model.state_dict(), save_path)
                print(f"Model saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CRNN for license plate OCR")
    parser.add_argument("--train-dir", default=os.path.join("dataset", "crnn_data_final", "train"))
    parser.add_argument("--val-dir", default=os.path.join("dataset", "crnn_data_final", "val"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-path", default=os.path.join("models", "crnn_ocr.pt"))
    parser.add_argument("--resume-path", default=os.path.join("models", "crnn_ocr.pt"))
    parser.add_argument("--synthetic-samples", type=int, default=0, help="Number of synthetic train samples to generate on the fly")
    parser.add_argument("--synthetic-val-samples", type=int, default=0, help="Number of synthetic validation samples to generate on the fly")
    args = parser.parse_args()

    train_datasets = []
    val_datasets = []

    if os.path.exists(args.train_dir):
        train_datasets.append(CRNNDataset(CHAR_LIST, args.train_dir, transform=get_training_augmentations()))
    if os.path.exists(args.val_dir):
        val_datasets.append(CRNNDataset(CHAR_LIST, args.val_dir))
    if args.synthetic_samples > 0:
        train_datasets.append(SyntheticPlateDataset(CHAR_LIST, sample_count=args.synthetic_samples))
    if args.synthetic_val_samples > 0:
        val_datasets.append(SyntheticPlateDataset(CHAR_LIST, sample_count=args.synthetic_val_samples))

    if not train_datasets:
        raise FileNotFoundError("No CRNN training data found. Provide --train-dir or --synthetic-samples.")
    if not val_datasets:
        raise FileNotFoundError("No CRNN validation data found. Provide --val-dir or --synthetic-val-samples.")

    train_dataset = train_datasets[0] if len(train_datasets) == 1 else ConcatDataset(train_datasets)
    val_dataset = val_datasets[0] if len(val_datasets) == 1 else ConcatDataset(val_datasets)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn_crnn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn_crnn,
    )

    print(f"Training CRNN with {len(train_dataset)} samples and validating on {len(val_dataset)} samples.")
    train_crnn_model(
        train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        save_path=args.save_path,
        resume_path=args.resume_path,
    )
