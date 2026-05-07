import numpy as np
from collections import defaultdict

def ctc_beam_search_decoder(probs, char_list, beam_size=10):
    """
    Standard CTC Beam Search Decoder
    Args:
        probs (np.ndarray): Tensor of shape (time_steps, num_classes) representing softmax probabilities.
        char_list (list): List of characters matching indices 1 to n. 0 is assumed to be blank/pad.
        beam_size (int): Size of the beam.
    Returns:
        str: Decoded string based on highest probability path.
        float: Path confidence.
    """
    # A beam is a tuple of (prefix_str, dict_of_probs)
    # dict stores: { 'b': prob_ending_in_blank, 'nb': prob_ending_in_non_blank }
    
    # Initialize with empty prefix
    init_beam = {tuple(): {'b': 1.0, 'nb': 0.0}}
    
    for t in range(probs.shape[0]):
        step_probs = probs[t]
        new_beam = defaultdict(lambda: {'b': 0.0, 'nb': 0.0})
        
        for prefix, path_probs in init_beam.items():
            prob_b = path_probs['b']
            prob_nb = path_probs['nb']
            prob_total = prob_b + prob_nb
            
            # 1. Update blank path
            blank_prob = step_probs[0]
            new_beam[prefix]['b'] += prob_total * blank_prob
            
            # 2. Update non-blank paths
            for c_idx in range(1, len(step_probs)):
                char_prob = step_probs[c_idx]
                if char_prob < 1e-4: # Prune highly unlikely tokens to save computation
                    continue
                    
                char = char_list[c_idx - 1]
                
                # Extending the prefix
                if len(prefix) > 0 and prefix[-1] == char:
                    # Same character extending:
                    # If prev ended in blank, it's a NEW character.
                    # If prev ended in non-blank, it collapses (same character block).
                    
                    # Collapsing block (remains same prefix)
                    new_beam[prefix]['nb'] += prob_nb * char_prob
                    
                    # New distinct character block (must go through blank)
                    new_prefix = prefix + (char,)
                    new_beam[new_prefix]['nb'] += prob_b * char_prob
                else:
                    # Different character extending (can come from either b or nb)
                    new_prefix = prefix + (char,)
                    new_beam[new_prefix]['nb'] += prob_total * char_prob
                    
        # Sort and prune beam
        sorted_beam = sorted(
            new_beam.items(), 
            key=lambda x: x[1]['b'] + x[1]['nb'], 
            reverse=True
        )
        # Keep top k
        init_beam = dict(sorted_beam[:beam_size])
        
    if not init_beam:
        return "", 0.0
        
    best_prefix, best_probs = list(init_beam.items())[0]
    final_prob = best_probs['b'] + best_probs['nb']
    
    return "".join(best_prefix), final_prob
