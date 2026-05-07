#!/usr/bin/env python3
"""
Direct test of CRNN model to diagnose training issues.
"""

import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from recognition.train_crnn import CRNN, CHAR_LIST

def test_crnn_model():
    """Test CRNN model on sample training images."""
    
    device = torch.device("cpu")
    
    # Load model
    model_path = "models/crnn_ocr.pt"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return
    
    print(f"Loading model: {model_path}")
    model = CRNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Get sample images from training data
    train_dir = "dataset/crnn_data_final/train"
    image_files = [f for f in os.listdir(train_dir) if f.endswith('.jpg') or f.endswith('.png')][:10]
    
    print(f"\nTesting on {len(image_files)} training samples:")
    print("=" * 80)
    
    for img_file in image_files:
        # Extract label from filename
        label = img_file.split('_')[0].upper()
        
        # Load and preprocess image
        img_path = os.path.join(train_dir, img_file)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Could not read: {img_file}")
            continue
        
        # Preprocess
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (128, 32), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)  # (1, 32, 128)
        img = torch.from_numpy(img).unsqueeze(0).to(device)  # (1, 1, 32, 128)
        
        # Forward pass
        with torch.no_grad():
            output = model(img)  # (T, B, C)
        
        # Decode output
        output_np = output.cpu().numpy()
        T, B, C = output_np.shape
        
        # Print raw output statistics
        print(f"\nImage: {img_file}")
        print(f"  Expected Label: {label}")
        print(f"  Output shape: {output_np.shape} (T={T}, B={B}, C={C})")
        print(f"  Output range: [{output_np.min():.4f}, {output_np.max():.4f}]")
        
        # Get predictions (argmax)
        predictions = np.argmax(output_np, axis=2)  # (T, B)
        predictions = predictions[:, 0]  # (T,)
        
        # Convert indices to characters
        char_predictions = []
        for idx in predictions:
            if idx == 0:
                char_predictions.append("_")  # CTC blank
            elif idx <= len(CHAR_LIST):
                char_predictions.append(CHAR_LIST[idx - 1])
            else:
                char_predictions.append("?")
        
        print(f"  Predicted indices: {list(predictions[:20])}")
        print(f"  Predicted chars: {''.join(char_predictions[:20])}")
        
        # Get confidence scores
        probs = torch.softmax(output, dim=2)  # (T, B, C)
        max_probs = probs.max(dim=2)[0].cpu().numpy()[:, 0]  # (T,)
        avg_confidence = max_probs.mean()
        print(f"  Avg confidence: {avg_confidence:.4f}")

if __name__ == "__main__":
    test_crnn_model()
