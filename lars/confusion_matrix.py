"""
Strict LARS Confusion Matrix based on the research paper.
Provides probabilities of character confusion.
"""

CONFUSION_WEIGHTS = {
    ('O', '0'): 0.31, ('0', 'O'): 0.31,
    ('I', '1'): 0.34, ('1', 'I'): 0.34,
    ('B', '8'): 0.27, ('8', 'B'): 0.27,
    ('S', '5'): 0.28, ('5', 'S'): 0.28,
    ('Z', '2'): 0.19, ('2', 'Z'): 0.19,
    ('G', '6'): 0.17, ('6', 'G'): 0.17,
}

CONFUSABLE_PAIRS = [('O', '0'), ('I', '1'), ('B', '8'), ('S', '5'), ('Z', '2'), ('G', '6')]
AMBIGUOUS_CHARS = set([c for pair in CONFUSABLE_PAIRS for c in pair])

def get_confusion_prob(c1: str, c2: str) -> float:
    return CONFUSION_WEIGHTS.get((c1, c2), 0.0)

def get_max_confusion(char: str) -> float:
    """Returns the highest confusion probability for a single character (alpha)."""
    probs = [v for k, v in CONFUSION_WEIGHTS.items() if k[0] == char]
    return max(probs) if probs else 0.0
