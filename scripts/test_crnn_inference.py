import os
import sys
import cv2
import numpy as np

# Ensure project root is on path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from recognition.recognize_characters import CharacterRecognizer

rec = CharacterRecognizer(model_path='models/crnn_ocr.pt')

# Synthetic plate image
img = np.zeros((32, 128, 3), dtype=np.uint8)
cv2.putText(img, 'WB06A1234', (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

print('Predicted (synthetic plate crop):', rec.recognize(img))

# Also test on the full synthetic test image used by main_pipeline
from pathlib import Path
img_path = Path(__file__).resolve().parents[1] / 'test_vehicle.jpg'
if img_path.exists():
    full_img = cv2.imread(str(img_path))
    print('Predicted (full synthetic image):', rec.recognize(full_img))
else:
    print('No test_vehicle.jpg found to run full-image test.')
