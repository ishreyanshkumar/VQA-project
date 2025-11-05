import torch

def text_to_indices(text, w2i, max_len, start_idx, end_idx, unk_idx):
    """Converts text to a tensor of indices."""
    tokens = text.lower().split()[:max_len - 2] # Truncate
    indices = [start_idx]
    for token in tokens:
        # Use the correct unk_idx
        indices.append(w2i.get(token, unk_idx)) 
    indices.append(end_idx)
    
    # Pad the sequence to max_len
    padded_indices = indices + [0] * (max_len - len(indices))
    
    # Ensure it doesn't exceed max_len
    return torch.tensor(padded_indices[:max_len], dtype=torch.long)


def decode_tokens(generated_indices, i2w, start_idx, end_idx, unk_token):
    """Converts token indices to a clean string."""
    if generated_indices is None or len(generated_indices) == 0:
        return "Model did not generate an explanation."
        
    explanation_indices = generated_indices[0].cpu().tolist()
    explanation_words = []
    
    for idx in explanation_indices:
        if idx == start_idx:
            continue
        if idx == end_idx:
            break
        
        # JSON keys from json.dump are strings
        word = i2w.get(str(idx), unk_token)
        explanation_words.append(word)
        
    return " ".join(explanation_words)