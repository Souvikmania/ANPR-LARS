import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from lars.lars_deep_model import MultimodalDeepLARS, DeepLARS_TextOnly, encode_text

class MultimodalLARSDataset(Dataset):
    """
    Dataset loader for End-to-End LARS training.
    Assumes a CSV with: image_path, ocr_string, target_risk_label (0=Safe, 1=Risky)
    """
    def __init__(self, csv_file, augment=False):
        self.data = pd.read_csv(csv_file)
        self.augment = augment
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = row['image_path']
        text = str(row['ocr_string'])
        label = float(row['target_risk_label'])
        
        # Text Encoding
        text_tensor = encode_text(text)
        
        # Image Processing
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
             img = np.zeros((32, 128), dtype=np.uint8) # Fallback blank
        else:
             img = cv2.resize(img, (128, 32))
             
        # Deep Learning Augmentations (Bullet 1 & 5)
        if self.augment:
             if np.random.rand() > 0.5:
                 img = cv2.GaussianBlur(img, (3, 3), 0) # Blur
             if np.random.rand() > 0.5:
                 import torchvision.transforms.functional as TF
                 from PIL import Image
                 img_pil = Image.fromarray(img)
                 # Rotation invariant robustness
                 img_pil = TF.rotate(img_pil, np.random.uniform(-5, 5))
                 img = np.array(img_pil)
                 
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img).unsqueeze(0) # (1, H, W)
        
        label_tensor = torch.tensor([label], dtype=torch.float32)
        
        return text_tensor, img_tensor, label_tensor

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for text, img, label in loader:
        text, img, label = text.to(device), img.to(device), label.to(device)
        
        optimizer.zero_grad()
        # Supports multimodal fusion automatically
        logits = model(text, img)
        loss = criterion(logits, label)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    return total_loss / len(loader)

def train_deep_lars_system(csv_path="data/lars_training_data.csv", multimodal=True, epochs=10):
    """
    Implements Bullet 5: Training Strategy for Neural LARS Feature Fusion.
    Applies Binary Cross Entropy + Positivity class balancing via BCEWithLogitsLoss weight.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training Deep LARS System on {device}")
    
    if not os.path.exists(csv_path):
        print(f"⚠️ Missing {csv_path}. Please generate real+synthetic plates dataset first.")
        return
        
    dataset = MultimodalLARSDataset(csv_path, augment=True)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    model = MultimodalDeepLARS().to(device) if multimodal else DeepLARS_TextOnly().to(device)
    
    # Class balancing (positive targets are usually rarer)
    # Using pos_weight in BCE
    pos_weight = torch.tensor([3.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Transfer learning / Fine-tuning optimized optimizer
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    for epoch in range(epochs):
        loss = train_epoch(model, loader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{epochs} | BCE Loss: {loss:.4f}")
        
    # Serialize to ONNX path or standard weights (Bullet 7)
    out_path = "models/deep_lars_multimodal.pt"
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"✅ Saved trained Pure Deep Learning model to {out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/lars_training_data.csv", help="Training dataset CSV")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    
    train_deep_lars_system(args.data, epochs=args.epochs)
