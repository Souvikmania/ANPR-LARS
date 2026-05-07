import cv2
import numpy as np
from typing import Dict, Tuple

def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()

def apply_clahe(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)

def sharpen_image(gray: np.ndarray) -> np.ndarray:
    # Unsharp masking
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

def denoise_image(gray: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(gray, 3)

def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8
    )

def build_refined_preprocessing(image: np.ndarray) -> Dict[str, np.ndarray]:
    """
    STRICT RESEARCH PAPER PREPROCESSING:
    1. Grayscale
    2. Resize (Width: 200-300, Height: 60-100)
    3. CLAHE
    4. Sharpening
    5. Adaptive Thresholding
    6. Noise Removal
    """
    # 1. Grayscale
    gray = ensure_grayscale(image)
    
    # 2. Resize to optimal Research Dimension (300x80)
    gray = cv2.resize(gray, (300, 80), interpolation=cv2.INTER_LANCZOS4)
    
    # 3. CLAHE
    enhanced = apply_clahe(gray)
    
    # 4. Sharpen
    sharpened = sharpen_image(enhanced)
    
    # 5. Adaptive Threshold
    thresh = adaptive_threshold(sharpened)
    
    # 6. Noise Removal (on thresholded output)
    denoised = denoise_image(thresh)
    
    # Check for inversion (Paper assumes black text on white bg)
    # We check border mean
    edge_mean = np.mean(np.concatenate([denoised[0,:], denoised[-1,:], denoised[:,0], denoised[:,-1]]))
    if edge_mean < 127: # Dark background
        denoised = cv2.bitwise_not(denoised)
        
    return {
        "original_gray": gray,
        "enhanced": enhanced,
        "sharpened": sharpened,
        "adaptive": denoised
    }
