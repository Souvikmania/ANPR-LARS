import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# A list of characters we expect (0-9, A-Z)
CHAR_VOCAB = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ "
char_to_idx = {char: idx + 1 for idx, char in enumerate(CHAR_VOCAB)} # 1-indexed, 0 is PAD
idx_to_char = {idx: char for char, idx in char_to_idx.items()}
VOCAB_SIZE = len(char_to_idx) + 1 # +1 for padding

class DeepLARS_TextOnly(nn.Module):
    """
    LSTM/Transformer based LARS ambiguity detection.
    Reads the predicted OCR sequence and learns ambiguity directly from context.
    """
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=64, hidden_size=128, num_layers=2):
        super(DeepLARS_TextOnly, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Bi-LSTM for sequence context modeling
        self.lstm = nn.LSTM(
            input_size=embed_dim, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        
        # Classifier
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(64, 1) # Single output for Binary Risk Score

    def forward(self, x):
        # x shape: (batch_size, sequence_length)
        x = self.embedding(x)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take the last hidden state of both directions
        hidden = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        
        x = F.relu(self.fc1(hidden))
        x = self.dropout(x)
        
        # BCEWithLogitsLoss should be used in training, so no sigmoid here.
        # But we'll output raw logits
        logits = self.out(x)
        return logits


class MultimodalDeepLARS(nn.Module):
    """
    State-of-the-art Deep Fusion:
    Takes BOTH the cropped plate image (for visual ambiguity/noise) 
    AND the OCR sequence (for contextual ambiguity).
    """
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=64, hidden_size=128, cnn_out_dim=128):
        super(MultimodalDeepLARS, self).__init__()
        
        # --- TEXT ENCODER (LSTM) ---
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        
        # --- VISION ENCODER (CNN) ---
        # Very lightweight CNN for ambiguity extraction
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 64x16
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32x8
            
            nn.Conv2d(64, cnn_out_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(cnn_out_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), # Global Average Pool
            nn.Flatten()
        )
        
        # --- FUSION CLASSIFIER ---
        # Vision embedding + Bidirectional LSTM embedding
        fusion_dim = cnn_out_dim + (hidden_size * 2)
        
        self.fc1 = nn.Linear(fusion_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.4)
        self.out = nn.Linear(64, 1)

    def forward(self, text_seq, image_tensor):
        # Text Forward
        text_emb = self.embedding(text_seq)
        _, (h_n, _) = self.lstm(text_emb)
        text_features = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1) # (batch, hidden_size*2)
        
        # Image Forward
        image_features = self.cnn(image_tensor) # (batch, cnn_out_dim)
        
        # Fusion
        fused = torch.cat((text_features, image_features), dim=1)
        
        x = F.relu(self.fc1(fused))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        logits = self.out(x)
        return logits

def encode_text(text, max_len=12):
    """Utility to convert text to tensor for the DeepLARS model"""
    text = text.upper()
    encoded = [char_to_idx.get(char, 0) for char in text]
    # Pad to max_len
    if len(encoded) < max_len:
         encoded = encoded + [0] * (max_len - len(encoded))
    else:
         encoded = encoded[:max_len]
    return torch.tensor(encoded, dtype=torch.long)

class DeepLARSPredictor:
    def __init__(self, model_path="models/deep_lars_multimodal.pt", use_multimodal=False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_multimodal = use_multimodal
        
        if use_multimodal:
            self.model = MultimodalDeepLARS().to(self.device)
        else:
            self.model = DeepLARS_TextOnly().to(self.device)
            
        # Load weights if available
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            print(f"[DeepLARS] Loaded neural risk model from {model_path}.")
        else:
            print(f"[DeepLARS] WARNING: No neural weights found at {model_path}. Using uninitialized/fallback inference.")
            
    def predict(self, text: str, plate_img_gray=None) -> float:
        """
        Calculates Risk Score using pure Deep Learning.
        Output is bounded mapped between 0.0 to 1.0 using Sigmoid.
        """
        self.model.eval()
        with torch.no_grad():
            seq_tensor = encode_text(text).unsqueeze(0).to(self.device)
            
            if self.use_multimodal:
                if plate_img_gray is None:
                    raise ValueError("Multimodal model requires cropped plate image.")
                
                # Image normalization
                import cv2
                img = cv2.resize(plate_img_gray, (128, 32)) / 255.0
                img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
                
                logits = self.model(seq_tensor, img_tensor)
            else:
                logits = self.model(seq_tensor)
                
            risk_prob = torch.sigmoid(logits).item()
            return risk_prob
