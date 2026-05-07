import os
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch

def _resolve_workspace_root() -> str:
    candidates = [
        r"C:\Users\souvi\Downloads\ANPR-LARS",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        os.getcwd(),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


PROJECT_ROOT = _resolve_workspace_root()
os.environ["YOLO_CONFIG_DIR"] = os.path.join(PROJECT_ROOT, ".ultralytics")
from ultralytics import YOLO


@dataclass
class PlateDetection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    plate_image: np.ndarray


class PlateDetector:
    def __init__(self, model_path: str = "../models/plate_detector.pt", padding: Tuple[int, int] = (5, 3), 
                 confidence_threshold: float = 0.65):
        """Initializes the YOLOv8 license plate detector.
        
        Args:
            model_path: Path to YOLOv8 weights
            padding: Padding around plate crop
            confidence_threshold: Only keep detections above this confidence (0.0-1.0)
                                 Default 0.65 filters out false positives effectively
                                 Use 0.5 for permissive, 0.7+ for strict filtering
        """
        if not os.path.isabs(model_path):
            current_dir = os.path.dirname(os.path.abspath(__file__))
            candidate1 = os.path.abspath(os.path.join(current_dir, model_path))
            candidate2 = os.path.abspath(os.path.join(os.getcwd(), model_path))

            if os.path.exists(candidate2):
                self.model_path = candidate2
            elif os.path.exists(candidate1):
                self.model_path = candidate1
            else:
                self.model_path = os.path.abspath(model_path)
        else:
            self.model_path = model_path
            
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"YOLO plate detector weights were not found at '{self.model_path}'. "
                "Train the detector with detection/train_yolo.py or pass --plate-model."
            )

        self.padding = padding
        self.confidence_threshold = max(0.0, min(1.0, confidence_threshold))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(self.model_path)
        self.model.to(self.device)

    def detect(self, image: np.ndarray) -> List[PlateDetection]:
        """Runs YOLO plate detection and returns padded crops with bounding boxes.
        
        Uses configurable confidence threshold to filter false positives.
        Detections sorted by confidence (highest first).
        """
        detections: List[PlateDetection] = []
        h, w = image.shape[:2]
        
        # Run detection with the configured confidence threshold
        results = self.model(image, verbose=False, conf=self.confidence_threshold, iou=0.3)

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                # 1. Get raw YOLO coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0].item()) if box.conf is not None else 0.0

                # Skip if below threshold (double-check)
                if confidence < self.confidence_threshold:
                    continue

                # 2. Add safety padding (Essential: prevent cutting off edge characters)
                box_w = max(1, x2 - x1)
                box_h = max(1, y2 - y1)
                x_p = max(self.padding[0], int(box_w * 0.05))
                y_p = max(self.padding[1], int(box_h * 0.05))
                
                px1 = max(0, x1 - x_p)
                py1 = max(0, y1 - y_p)
                px2 = min(w, x2 + x_p)
                py2 = min(h, y2 + y_p)

                # 3. Extract final padded crop
                plate_img = image[py1:py2, px1:px2]
                if plate_img.size == 0:
                    continue

                detections.append(
                    PlateDetection(
                        bbox=(px1, py1, px2, py2),
                        confidence=confidence,
                        plate_image=plate_img,
                    )
                )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections

    def detect_and_crop(self, image: np.ndarray) -> List[np.ndarray]:
        """Backward-compatible wrapper returning only cropped plate images."""
        return [detection.plate_image for detection in self.detect(image)]
