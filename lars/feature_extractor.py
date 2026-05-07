import math
import numpy as np
from collections import Counter
from lars.confusion_matrix import get_max_confusion, CONFUSION_WEIGHTS, AMBIGUOUS_CHARS, CONFUSABLE_PAIRS
from typing import Dict

def positional_entropy(plate_text: str) -> float:
    """Calculates Shannon entropy purely based on ambiguous vs. non-ambiguous positions."""
    if not plate_text:
        return 0.0
    
    # 1 for ambiguous char, 0 for clear char
    binary_pattern = [1 if c in AMBIGUOUS_CHARS else 0 for c in plate_text]
    count_1 = sum(binary_pattern)
    count_0 = len(plate_text) - count_1
    
    entropy = 0.0
    for count in (count_0, count_1):
        if count > 0:
            p = count / len(plate_text)
            entropy -= p * math.log2(p)
            
    return entropy

def count_confusion_pairs(plate_string: str) -> int:
    """
    Count actual confusion pairs that appear in the plate.
    E.g., if plate has both O and 0, count that as one pair occurrence.
    """
    chars = set(plate_string.upper())
    pair_count = 0
    
    for c1, c2 in CONFUSABLE_PAIRS:
        if c1 in chars and c2 in chars:
            pair_count += 1
    
    return pair_count

def adjacent_confusion_score(plate_string: str) -> float:
    """
    Score based on adjacent characters that could be confused.
    Adjacent confusions are more dangerous than separated ones.
    """
    if len(plate_string) < 2:
        return 0.0
    
    chars = plate_string.upper()
    score = 0.0
    
    for i in range(len(chars) - 1):
        c1, c2 = chars[i], chars[i+1]
        # Check if they form a confusable pair (either direction)
        if (c1, c2) in CONFUSION_WEIGHTS or (c2, c1) in CONFUSION_WEIGHTS:
            confusion_prob = CONFUSION_WEIGHTS.get((c1, c2), CONFUSION_WEIGHTS.get((c2, c1), 0.0))
            score += confusion_prob
    
    return score / len(chars)

def extract_lars_features(plate_string: str) -> Dict[str, float]:
    """
    IMPROVED LARS feature extraction with better discrimination.
    Returns 10 features that can distinguish safe from risky plates.
    """
    # Safe fallback if empty string
    if not plate_string:
        return {
            "confusion_pair_count": 0.0,
            "adjacent_confusion_score": 0.0,
            "alpha_mean": 0.0,
            "alpha_max": 0.0,
            "alpha_variance": 0.0,
            "confusable_density": 0.0,
            "repetition_score": 0.0,
            "pattern_entropy": 0.0,
            "weighted_confusion": 0.0,
            "max_repetition": 0.0,
        }
        
    chars = list(plate_string.upper())
    length = len(chars)

    # 1. Actual confusion pair count (NEW - most important feature)
    confusion_pair_count = float(count_confusion_pairs(plate_string))

    # 2. Adjacent confusion score (NEW - highest risk)
    adjacent_confusion = adjacent_confusion_score(plate_string)

    # 3-5. Character Similarity (alpha) - keep for compatibility
    alphas = [get_max_confusion(c) for c in chars]
    alpha_mean = float(np.mean(alphas))
    alpha_max = float(np.max(alphas))
    alpha_variance = float(np.var(alphas))

    # 6. Confusable character density
    confusable_count = float(sum(1 for c in chars if c in AMBIGUOUS_CHARS))
    confusable_density = confusable_count / length if length > 0 else 0.0

    # 7. Repetition Score
    counts = Counter(chars)
    repeated_ambig = sum(counts[c] for c in counts if c in AMBIGUOUS_CHARS and counts[c] > 1)
    repetition_score = repeated_ambig / length if length > 0 else 0.0

    # 8. Pattern Entropy
    pattern_entropy = positional_entropy(plate_string)

    # 9. Weighted confusion (similar to visual similarity but more accurate)
    weighted_confusion = float(sum(alphas) / length) if length > 0 else 0.0

    # 10. Maximum character repetition
    max_repetition = float(max(counts.values())) / length if counts else 0.0

    return {
        "confusion_pair_count": confusion_pair_count,
        "adjacent_confusion_score": adjacent_confusion,
        "alpha_mean": alpha_mean,
        "alpha_max": alpha_max,
        "alpha_variance": alpha_variance,
        "confusable_density": confusable_density,
        "repetition_score": repetition_score,
        "pattern_entropy": pattern_entropy,
        "weighted_confusion": weighted_confusion,
        "max_repetition": max_repetition,
    }
