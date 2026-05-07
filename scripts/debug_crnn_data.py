#!/usr/bin/env python3
"""
Debug script to check what the CRNN dataset is actually loading.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.dataset_loader import CRNNDataset, collate_fn_crnn
from training.augmentation import get_training_augmentations
from recognition.train_crnn import CHAR_LIST
from torch.utils.data import DataLoader

# Load dataset
train_dir = "dataset/crnn_data_final/train"
val_dir = "dataset/crnn_data_final/val"

train_dataset = CRNNDataset(CHAR_LIST, train_dir, transform=get_training_augmentations())
val_dataset = CRNNDataset(CHAR_LIST, val_dir)

print(f"CHAR_LIST: {CHAR_LIST}")
print(f"Train dataset size: {len(train_dataset)}")
print(f"Val dataset size: {len(val_dataset)}")
print()

# Check first 10 samples
print("First 10 training samples:")
print("-" * 80)
for i in range(min(10, len(train_dataset))):
    image, target, target_len, label_str = train_dataset[i]
    print(f"Sample {i}: Label='{label_str}', Target indices={target.tolist()}, Target length={target_len.item()}")
    print(f"  Image shape: {image.shape}, min={image.min():.3f}, max={image.max():.3f}")
print()

# Check with DataLoader and collate function
print("Testing DataLoader with batch size 4:")
print("-" * 80)
train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn_crnn,
)

for batch_idx, (images, targets, target_lengths, label_strs) in enumerate(train_loader):
    if batch_idx > 0:
        break
    
    print(f"Batch {batch_idx}:")
    print(f"  Images shape: {images.shape}")
    print(f"  Targets: {targets.tolist()}")
    print(f"  Target lengths: {target_lengths.tolist()}")
    print(f"  Label strings: {label_strs}")
    print(f"  Targets breakdown:")
    offset = 0
    for i, length in enumerate(target_lengths.tolist()):
        batch_targets = targets[offset:offset+length].tolist()
        char_labels = [CHAR_LIST[idx-1] if idx > 0 else '?' for idx in batch_targets]
        print(f"    Sample {i} (label='{label_strs[i]}'): indices={batch_targets}, chars={''.join(char_labels)}")
        offset += length
