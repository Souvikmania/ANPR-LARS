import re
from typing import Dict, Union, Tuple
from lars.lars_model import STATE_CODES

AMBIG_MAP = {
    '0': 'OQD', 'O': '0QD', 'D': '0OQ',
    '8': 'B3S', 'B': '8RS',
    '1': '0ITJLF', 'I': '1TL4', 'L': '41I', 'F': '1P',
    'Z': '27', '2': 'Z7',
    '5': 'S3', 'S': '58',
    'G': '6C', '6': 'G',
    '4': 'A', 'A': '4',
    'Q': '0O', 'R': 'B', 'T': '1I',
    'M': 'NN', 'H': 'MUV', 'N': 'M', 'V': 'UWYH',
    'K': 'F', 'H': 'R', 'R': 'H'
}

# Multi-character common OCR failures (over-segmentation)
COLLAPSE_MAP = {
    '88': 'H',
    '11': 'H',
    '17': 'H',
    'VV': 'W',
    '00': 'Q',
}

def clean_ocr_text(text: str) -> str:
    noise = ["IND", "INDIA", "GOVT", "GOVERNMENT", "BHARAT"]
    clean = text.upper()
    for w in noise:
        clean = clean.replace(w, "")
    return "".join(c for c in clean if c.isalnum())

def force_format(text: str, target_p: str) -> Tuple[str, float]:
    """Forces text exactly into target pattern, handling Indian confusion mapping."""
    if len(text) != len(target_p): return text, 0.0
    res = list(text)
    score = 0
    for i in range(len(text)):
        char, goal = text[i], target_p[i]
        curr = 'L' if char.isalpha() else 'D'
        
        # Check for better alternatives in AMBIG_MAP even if it fits the format
        # but only if the alternate is a digit-to-digit or letter-to-letter swap
        alts = [c for c in AMBIG_MAP.get(char, "") if (goal == 'L' and c.isalpha()) or (goal == 'D' and c.isdigit())]
        
        if curr == goal:
            # If it fits the goal, we keep it but check if there's a priority swap (like 1->0 in Tripura)
            # For now, let's keep it but slightly reward it.
            score += 1.0
        elif alts:
            # Need to swap
            res[i] = alts[0]
            score += 0.8
        else:
            # Forced dict fallback
            if goal == 'L':
                res[i] = {'0':'O','1':'I','2':'Z','8':'B','5':'S','6':'G','4':'A','7':'Z','9':'G','3':'S'}.get(char, 'X')
            else:
                res[i] = {'O':'0','I':'1','L':'1','B':'8','S':'5','Z':'2','G':'6','A':'4','H':'4','T':'1','Q':'0','F':'1','P':'1'}.get(char, '0')
            score += 0.3
    return "".join(res), score / len(text)

def expand_candidates(text: str) -> list:
    """Handles multi-character misrecognitions e.g. 88 -> H and specific state-series hallucinations."""
    cands = [text]
    for m_from, m_to in COLLAPSE_MAP.items():
        if m_from in text:
            # Add collapsed version
            cands.append(text.replace(m_from, m_to))
            
    # SPECIFIC INDIAN STATE-CODE MISIDENTIFICATION EXPANSION
    # We use a mutable base to capture multiple transformations
    alt_text = text
    if "TR13" in alt_text: alt_text = alt_text.replace("TR13", "TR03")
    if "MK" in alt_text and "TR" in alt_text: alt_text = alt_text.replace("MK", "MF")
    if alt_text.startswith("HB"): alt_text = alt_text.replace("HB", "HR", 1)
    if "MHB" in alt_text: alt_text = alt_text.replace("MHB", "MHR") # Common for MH-series
    
    if alt_text != text:
        cands.insert(0, alt_text)
        
    return cands

def correct_plate_text(ocr_input: Union[object, str]) -> Dict[str, object]:
    """STRICT FORMAT-AWARE CORRECTION FOR INDIAN PLATES"""
    if hasattr(ocr_input, 'normalized_text'):
        raw = str(ocr_input.normalized_text)
        seq_conf = float(getattr(ocr_input, 'sequence_confidence', 0.5))
    else:
        raw = str(ocr_input)
        seq_conf = 0.5
        
    clean = clean_ocr_text(raw)
    if not clean: 
        return {"original_ocr": "", "corrected_plate": "", "lars_score": 1.0, "risk": "N/A", "correction_confidence": 0}

    # Expand candidates explicitly
    clean_variants = expand_candidates(clean)

    # Strict Indian Plate Patterns
    patterns = [
        "LLDDLLDDDD",  # WB12AB1234 (10) Standard
        "LLDDLDDDD",   # HP01H5011 (9)
        "DDLLDDDDLL",  # 22BH1234AA (10) BH Series Long
        "DDLLDDDDL",   # 22BH1234A (9) BH Series Short
        "LLDDDDDD",    # MH121234 (8) Commercial/Older
        "LLLDDDD",     # ABC1234 (7) Very old
        "LLDDLDD",     # MH12A12 (7) Two wheeler
    ]

    best_score = -1
    best_cand = clean[:10]

    # Protect obvious valid prefixes from being overwritten (like 22BH)
    has_bh_prefix = clean[:2].isdigit() and clean[2:4] == "BH"
    has_state_prefix = clean[:2] in STATE_CODES
    
    for variant in clean_variants:
        # Check lengths aggressively and safely
        for length in range(7, 12): 
            if length > len(variant): continue
            
            for i in range(len(variant) - length + 1):
                window = variant[i:i+length]
                
                for pat in patterns:
                    if len(pat) == len(window):
                        # DO NOT FORCE BH PREFIX INTO PURE-LETTER PREFIX PATTERNS
                        if has_bh_prefix and pat.startswith("LL"):
                            continue
                            
                        # DO NOT FORCE STATE PREFIX INTO BH PATTERNS
                        if has_state_prefix and pat.startswith("DDLL"):
                            continue

                        cand, score = force_format(window, pat)
                        
                        # Extreme penalty if the state code isn't valid for standard plates
                        if pat.startswith("LL") and cand[:2] not in STATE_CODES:
                            score -= 0.8  # Severely penalize replacing 22 with ZZ
                        elif pat.startswith("LL") and cand[:2] in STATE_CODES:
                            score += 0.5
                            
                        # BH series specific bonus
                        if pat.startswith("DDLL") and cand[2:4] == "BH":
                            score += 0.8
                        # Penalty for 11-char plates on standard states (AP/TS/MH variants use it occasionally, RJ rarely)
                        if len(pat) == 11 and cand[:2] not in ["AP", "TS", "MH"]:
                            score -= 0.6
                            
                        # Significant length bonus to prevent forcing 10-char plates into 7-char fragments
                        length_bonus = (length - 7) * 0.15
                        final_score = score + length_bonus
                        
                        if final_score > best_score:
                            best_score = final_score
                            best_cand = cand
                            
    # Fallback to original if no high-confident pattern emerges (Score too low implies brutal forcing)
    if best_score < 0.6:
        best_cand = clean[:10]

    try:
        from lars.lars_model import predict_lars_probability
        lars = predict_lars_probability(best_cand)
        l_score, risk = lars.score, lars.risk
    except: 
        l_score, risk = 0.5, "UNKNOWN"

    # Merge OCR sequence confidence with correction confidence
    # Score could be > 1.0 due to bonuses, normalize it via sigmoid and clamp
    capped_score = min(best_score / 1.5, 1.0) if best_score > 0 else 0.5
    final_conf = (seq_conf * 0.4) + (capped_score * 0.6)
    
    import math
    if final_conf > 1.0:
        final_conf = 1.0 / (1.0 + math.exp(-final_conf))
    final_conf = max(0.0, min(1.0, final_conf))

    return {
        "original_ocr": clean, 
        "corrected_plate": best_cand, 
        "lars_score": l_score, 
        "risk": risk,
        "ocr_confidence": seq_conf,
        "correction_confidence": float(final_conf)
    }
