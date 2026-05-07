import os
import sys
import re
from dataclasses import dataclass
from typing import List, Dict, Tuple, Union
import numpy as np
import cv2
import easyocr
from collections import Counter
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.image_processing import build_refined_preprocessing
from utils.beam_search import ctc_beam_search_decoder
from recognition.crnn_model import CRNN, CHAR_LIST

@dataclass
class OCRCharacterPrediction:
    index: int
    character: str
    confidence: float
    candidates: List[Dict[str, float]]

@dataclass
class OCRResult:
    raw_text: str
    normalized_text: str
    sequence_confidence: float
    characters: List[OCRCharacterPrediction]

def deskew_image(image: np.ndarray) -> np.ndarray:
    """Corrects perspective and skew for license plates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    coords = np.column_stack(np.where(gray > 0))
    if len(coords) == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    
    # Only correct if angle is significant
    if abs(angle) < 0.5:
        return image
        
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

class CharacterRecognizer:
    def __init__(self, debug_dir: str = None, model_path: str = "models/crnn_ocr.pt"):
        self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.crnn = None
        
        abs_model_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), model_path)
        if os.path.exists(abs_model_path):
            try:
                self.crnn = CRNN().to(self.device)
                self.crnn.load_state_dict(torch.load(abs_model_path, map_location=self.device))
                self.crnn.eval()
            except Exception as e:
                pass
                
    def recognize(self, plate_image: np.ndarray, enhanced_preprocessing: bool = False) -> OCRResult:
        """
        STRICT MULTI-RUN OCR PIPELINE with Optional ENHANCED Preprocessing for High-Risk failures.
        """
        if enhanced_preprocessing:
            plate_image = deskew_image(plate_image)
            
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY) if len(plate_image.shape) == 3 else plate_image.copy()
        
        # 1. CLAHE (Contrast Enhancement)
        clahe = cv2.createCLAHE(clipLimit=2.0 if not enhanced_preprocessing else 3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # 2. Edge Sharpening & Noise Removal
        if enhanced_preprocessing:
            # Denoise significantly first
            enhanced = cv2.fastNlMeansDenoising(enhanced, None, h=15)
            
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
        
        # 3. Adaptive Thresholding
        binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

        sources = [
            ("Original", gray, 1.2),
            ("CLAHE", enhanced, 1.0),
            ("Sharpened", sharpened, 1.0),
            ("Binary", binary, 0.7)
        ]
        
        # If enhanced mode, add an extremely contrast-boosted view
        if enhanced_preprocessing:
            alpha = 1.5
            beta = 20
            boosted = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
            sources.append(("Boosted", boosted, 1.0))
        
        all_candidates = []
        
        # Custom CRNN
        if self.crnn is not None:
            for name, img, weight_mul in sources:
                try:
                    crnn_img = cv2.resize(img, (128, 32), interpolation=cv2.INTER_LANCZOS4)
                    crnn_img = crnn_img.astype(np.float32) / 255.0
                    input_tensor = torch.from_numpy(crnn_img).unsqueeze(0).unsqueeze(0).to(self.device).float()
                    
                    with torch.no_grad():
                        output = self.crnn(input_tensor)
                    
                    # Pure Deep Learning: CTC Beam Search Decoding
                    probs = torch.softmax(output.squeeze(1), dim=-1).cpu().numpy()
                    text, avg_c = ctc_beam_search_decoder(probs, CHAR_LIST, beam_size=5)
                    avg_c = max(0.0, min(1.0, float(avg_c)))
                    
                    if 5 <= len(text) <= 13:
                        all_candidates.append((text, avg_c * weight_mul)) 
                except Exception:
                    pass

        # EasyOCR (as fallback / contextual ensemble)
        for name, img, weight_mul in sources:
            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                # Standard ensemble run with adjusted thresholds for sparse Indian plates
                ocr_out = self.reader.readtext(rgb, decoder='beamsearch', beamWidth=20, mag_ratio=1.5, width_ths=0.7, link_threshold=0.3)
                if ocr_out:
                    ocr_out.sort(key=lambda x: x[0][0][0])
                    raw = "".join(it[1] for it in ocr_out).upper().replace(" ", "")
                    text = re.sub(r'[^A-Z0-9]', '', raw)
                    conf = float(np.mean([it[2] for it in ocr_out]))
                    if 5 <= len(text) <= 13:
                        all_candidates.append((text, conf * weight_mul * 1.5))
            except Exception:
                continue

        if not all_candidates:
            return OCRResult("", "", 0.0, [])
        
        lengths = [len(c[0]) for c in all_candidates]
        count_map = Counter(lengths)
        if count_map.get(10, 0) >= 2 or (count_map.get(10, 0) >= 1 and len(count_map) > 1):
             target_len = 10
        elif count_map:
             target_len = count_map.most_common(1)[0][0]
        else:
             return OCRResult("", "", 0.0, [])
        
        final_chars = []
        char_confidences = []
        for i in range(target_len):
            votes: Dict[str, float] = {}
            for text, conf in all_candidates:
                if i < len(text):
                    char = text[i]
                    weight = conf * (2.0 if len(text) == 10 else (1.0 if len(text) == target_len else 0.5))
                    votes[char] = votes.get(char, 0.0) + weight
            
            if not votes: continue
                
            best_char = max(votes.items(), key=lambda x: x[1])[0]
            final_chars.append(best_char)
            total_v = sum(votes.values())
            char_conf = float(votes[best_char] / total_v) if total_v > 0 else 0.5
            char_confidences.append(char_conf)
            
        consensus_text = "".join(final_chars).upper()
        # Noise strip
        for noise in ["IND", "INDIA", "GOVT", "BHARAT"]:
            if consensus_text.startswith(noise):
                consensus_text = consensus_text[len(noise):]
            elif consensus_text.endswith(noise):
                consensus_text = consensus_text[:-len(noise)]

        # Character-level confusion correction is deferred to `post_ocr_correction.py`
        # ensuring it respects Indian Plate character classes (e.g., state code positions).
        
        # Fix: Remove obvious duplicated characters at the end from padding
        consensus_text = self._remove_edge_duplicates(consensus_text)

        avg_conf = float(np.mean(char_confidences)) if char_confidences else 0.0
        chars = [OCRCharacterPrediction(i, c, 0.9, [{"char": c, "score": 0.9}]) for i, c in enumerate(consensus_text)]
        return OCRResult(consensus_text, consensus_text, avg_conf, chars)
    

    
    def _remove_edge_duplicates(self, text: str) -> str:
        """
        Remove duplicate characters at the end from OCR seeing padding.
        
        Example: "TN33J13644" → "TN33J1364" (removes extra 4 from padding)
        This happens when detector crop includes extra pixels that OCR reads as extra chars.
        """
        if len(text) < 2:
            return text
        
        # Check if last character duplicates the second-to-last
        while len(text) >= 2 and text[-1] == text[-2]:
            text = text[:-1]
        
        return text
