
from typing import Tuple

from lars.feature_extractor import normalize_plate_string
from lars.lars_model import predict_lars_probability


def compute_lars_score(plate_string: str) -> Tuple[float, str]:
    normalized_plate = normalize_plate_string(plate_string)
    result = predict_lars_probability(normalized_plate)
    return result.score, result.risk
