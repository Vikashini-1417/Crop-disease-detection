
# Add this to your inference.py to reduce healthy bias:

def apply_bias_correction(probabilities, healthy_penalty=0.3):
    """Apply bias correction to reduce over-prediction of healthy classes"""
    corrected_probs = probabilities.clone()
    
    # Reduce confidence for healthy classes
    healthy_indices = [3, 4, 6, 10, 14]  # indices of healthy classes
    for idx in healthy_indices:
        corrected_probs[idx] *= (1 - healthy_penalty)
    
    # Re-normalize probabilities
    corrected_probs = F.softmax(corrected_probs, dim=0)
    return corrected_probs

# Usage in predict function:
probabilities = F.softmax(outputs[0], dim=0)
corrected_probabilities = apply_bias_correction(probabilities)
label_idx = torch.argmax(corrected_probabilities).item()
