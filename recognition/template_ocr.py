from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from recognition.crnn_model import CHAR_LIST


TEMPLATE_SIZE = (28, 40)
TEMPLATE_FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
)


@dataclass
class TemplateOCRResult:
    text: str
    confidence: float
    char_candidates: List[List[Tuple[str, float]]]


def _render_templates() -> Dict[str, List[np.ndarray]]:
    templates: Dict[str, List[np.ndarray]] = {char: [] for char in CHAR_LIST}
    width, height = TEMPLATE_SIZE
    for char in CHAR_LIST:
        for font in TEMPLATE_FONTS:
            canvas = np.full((height, width), 255, dtype=np.uint8)
            font_scale = 1.0
            thickness = 2
            text_size, baseline = cv2.getTextSize(char, font, font_scale, thickness)
            x = max(1, (width - text_size[0]) // 2)
            y = max(text_size[1] + 1, (height + text_size[1]) // 2)
            cv2.putText(canvas, char, (x, y), font, font_scale, 0, thickness, cv2.LINE_AA)
            _, binary = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            templates[char].append(binary)
    return templates


TEMPLATES = _render_templates()


def _prepare_gray(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray


def _binarize(gray: np.ndarray) -> np.ndarray:
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh == 0) < 0.25:
        thresh = cv2.bitwise_not(thresh)
    return thresh


def _split_wide_component(component: np.ndarray, bbox: Tuple[int, int, int, int]) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    x, y, w, h = bbox
    vertical_projection = np.sum(component > 0, axis=0)
    split_points: List[int] = []
    for idx in range(1, len(vertical_projection) - 1):
        if vertical_projection[idx] == 0 and vertical_projection[idx - 1] > 0 and vertical_projection[idx + 1] > 0:
            split_points.append(idx)

    if not split_points:
        return [(component, bbox)]

    pieces: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []
    start = 0
    for split in split_points + [component.shape[1]]:
        if split - start < 4:
            start = split + 1
            continue
        sub = component[:, start:split]
        coords = cv2.findNonZero(sub)
        if coords is None:
            start = split + 1
            continue
        sx, sy, sw, sh = cv2.boundingRect(coords)
        pieces.append((sub[sy:sy + sh, sx:sx + sw], (x + start + sx, y + sy, sw, sh)))
        start = split + 1
    return pieces or [(component, bbox)]


def _extract_char_regions(binary: np.ndarray) -> List[np.ndarray]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    regions: List[Tuple[int, np.ndarray]] = []
    height, width = binary.shape[:2]

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 20:
            continue
        if h < max(8, int(height * 0.25)):
            continue
        if w < 3:
            continue
        region = binary[y:y + h, x:x + w]
        if x < int(width * 0.1) and w > int(width * 0.08) and h > int(height * 0.7):
            # Ignore left-side strip like the Indian blue band.
            continue
        if w > int(width * 0.22):
            for piece, piece_bbox in _split_wide_component(region, (x, y, w, h)):
                regions.append((piece_bbox[0], piece))
        else:
            regions.append((x, region))

    regions.sort(key=lambda item: item[0])
    return [region for _, region in regions]


def _normalize_char_image(region: np.ndarray) -> np.ndarray:
    coords = cv2.findNonZero(region)
    if coords is None:
        return np.full((TEMPLATE_SIZE[1], TEMPLATE_SIZE[0]), 255, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    cropped = region[y:y + h, x:x + w]
    canvas = np.full((TEMPLATE_SIZE[1], TEMPLATE_SIZE[0]), 255, dtype=np.uint8)
    scale = min((TEMPLATE_SIZE[0] - 4) / max(w, 1), (TEMPLATE_SIZE[1] - 4) / max(h, 1))
    resized = cv2.resize(cropped, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    x_off = (TEMPLATE_SIZE[0] - resized.shape[1]) // 2
    y_off = (TEMPLATE_SIZE[1] - resized.shape[0]) // 2
    canvas[y_off:y_off + resized.shape[0], x_off:x_off + resized.shape[1]] = resized
    return canvas


def _match_char(region: np.ndarray, allowed_chars: Optional[str] = None) -> List[Tuple[str, float]]:
    normalized = _normalize_char_image(region)
    region_float = normalized.astype(np.float32) / 255.0
    scores: List[Tuple[str, float]] = []
    allowed = set(allowed_chars) if allowed_chars else None

    for char, template_list in TEMPLATES.items():
        if allowed is not None and char not in allowed:
            continue
        best = 0.0
        for template in template_list:
            template_float = template.astype(np.float32) / 255.0
            score = cv2.matchTemplate(region_float, template_float, cv2.TM_CCOEFF_NORMED)[0][0]
            if score > best:
                best = float(score)
        scores.append((char, best))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:5]


def recognize_with_templates(image: np.ndarray, allowed_chars: Optional[str] = None) -> TemplateOCRResult:
    gray = _prepare_gray(image)
    binary = _binarize(gray)
    regions = _extract_char_regions(binary)

    char_candidates: List[List[Tuple[str, float]]] = []
    chars: List[str] = []
    confidences: List[float] = []
    for region in regions:
        ranked = _match_char(region, allowed_chars=allowed_chars)
        if not ranked:
            continue
        char_candidates.append(ranked)
        chars.append(ranked[0][0])
        confidences.append(ranked[0][1])

    text = "".join(chars)
    confidence = float(np.mean(confidences)) if confidences else 0.0
    return TemplateOCRResult(text=text, confidence=confidence, char_candidates=char_candidates)
