import os
import sys

# Add project root to path
project_root = os.path.abspath(os.path.join(os.getcwd()))
sys.path.append(project_root)

from training.dataset_loader import CRNNDataset, collate_fn_crnn
from torch.utils.data import DataLoader

CHAR_LIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
train_dir = os.path.join(project_root, "dataset", "crnn_data_final", "train")

dataset = CRNNDataset(CHAR_LIST, train_dir)
print(f"Dataset size: {len(dataset)}")

if len(dataset) > 0:
    img, target, length, label = dataset[0]
    print(f"Sample 0: Label={label}, Target={target}, Length={length}")
    
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn_crnn)
    for batch in loader:
        images, targets, target_lengths, labels = batch
        print(f"Batch images shape: {images.shape}")
        print(f"Batch targets: {targets}")
        print(f"Batch target lengths: {target_lengths}")
        break
else:
    print("No images found!")
