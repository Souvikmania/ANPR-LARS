import re
from lars.lars_model import STATE_CODES

INDIAN_PATTERNS = [
    r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$', # MH12DE1234, KA01AA1234
    r'^[A-Z]{2}\d{2}[A-Z]{1}\d{4}$',  # HP01H5011
    r'^\d{2}BH\d{4}[A-Z]{1,2}$',      # 22BH1234A
    r'^\d{2}[A-Z]{2}\d{4}[A-Z]{1}$',  # Military
    r'^[A-Z]{3}\d{4}$',               # Older
    r'^[A-Z]{2}\d{7}$',               # Misc
]

def is_valid_format(plate: str) -> bool:
    """Checks if the plate string matches any known Indian format."""
    plate = plate.upper().strip()
    if not plate: return False
    
    for pattern in INDIAN_PATTERNS:
        if re.match(pattern, plate):
            return True
            
    # Length based fallback for unusual formats
    return 7 <= len(plate) <= 12

def _snap_state_code(text: str):
    """Snaps the first two characters to potential State Codes if ambiguous."""
    # Placeholder for actual snapping logic seen in trace scripts
    return [text]

def generate_candidates(text: str, max_candidates: int = 100):
    """
    Generates potential plate candidates by performing common character swaps.
    This is a simplified version of the LARS recovery logic.
    """
    # 1. Basic cleaning
    clean = "".join([c for c in text.upper() if c.isalnum()])
    if not clean: return []
    
    candidates = {clean}
    
    # Simple common swaps (single pass)
    # Optimized for speed and relevance to trace scripts
    swaps = {'HH': 'MH', 'IZ': '12', 'O': '0', '0': 'O', 'I': '1', '1': 'I', 'B': '8', '8': 'B', 'S': '5', '5': 'S'}
    
    # Try global swaps
    for s_from, s_to in swaps.items():
        if s_from in clean:
            candidates.add(clean.replace(s_from, s_to))
            
    # Try positional swaps (first two as state)
    if len(clean) >= 2:
        prefix = clean[:2]
        if prefix in swaps:
            candidates.add(swaps[prefix] + clean[2:])
            
    return list(candidates)[:max_candidates]
