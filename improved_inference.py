#!/usr/bin/env python3
"""
Improved Inference Script with Bias Correction
This script applies post-processing to reduce the model's bias toward healthy predictions
"""

import argparse
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import requests
from io import BytesIO

# Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ✅ Define class names used during training
CLASS_NAMES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy'
]

def apply_bias_correction(probabilities, healthy_penalty=0.5, confidence_threshold=0.8):
    """
    Apply bias correction to reduce over-prediction of healthy classes
    
    Args:
        probabilities: Raw model probabilities
        healthy_penalty: How much to reduce healthy class confidence (0.0-1.0)
        confidence_threshold: Above this confidence, apply stronger correction
    """
    corrected_probs = probabilities.clone()
    
    # Indices of healthy classes
    healthy_indices = [i for i, name in enumerate(CLASS_NAMES) if 'healthy' in name.lower()]
    
    # Get max probability
    max_prob = torch.max(probabilities).item()
    
    # Apply stronger correction for overconfident predictions
    penalty_factor = healthy_penalty
    if max_prob > confidence_threshold:
        penalty_factor = min(healthy_penalty * 1.5, 0.8)  # Increase penalty for overconfident
    
    # Reduce confidence for healthy classes
    for idx in healthy_indices:
        corrected_probs[idx] *= (1 - penalty_factor)
    
    # Re-normalize probabilities
    corrected_probs = F.softmax(corrected_probs, dim=0)
    return corrected_probs

def load_image(image_path_or_url):
    if image_path_or_url.startswith("http"):
        response = requests.get(image_path_or_url)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_path_or_url).convert("RGB")
    return transform(image).unsqueeze(0)

def predict(image_path_or_url: str, apply_correction=True, show_top_n=3):
    # ✅ Initialize model with correct number of classes
    model = models.mobilenet_v3_large()
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    
    # Load model from project root
    import os
    model_path = "final_model.pt" if os.path.exists("final_model.pt") else "weights/final_model.pt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found. Looked for: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    img_tensor = load_image(image_path_or_url)
    with torch.no_grad():
        outputs = model(img_tensor)
        raw_probs = F.softmax(outputs[0], dim=0)
        
        if apply_correction:
            # Apply bias correction
            corrected_probs = apply_bias_correction(raw_probs)
            probs_to_use = corrected_probs
            correction_note = " (bias-corrected)"
        else:
            probs_to_use = raw_probs
            correction_note = " (raw)"
        
        # Get top predictions
        top_probs, top_indices = torch.topk(probs_to_use, show_top_n)
        
        # Primary prediction
        label_idx = torch.argmax(probs_to_use).item()
        primary_label = CLASS_NAMES[label_idx]
        primary_confidence = probs_to_use[label_idx].item()
        
        return {
            'primary_label': primary_label,
            'primary_confidence': primary_confidence,
            'top_predictions': [(CLASS_NAMES[idx.item()], prob.item()) for prob, idx in zip(top_probs, top_indices)],
            'correction_applied': apply_correction,
            'correction_note': correction_note
        }

def format_prediction_output(result):
    """Format prediction results for display"""
    output = []
    output.append(f"🎯 Primary Prediction{result['correction_note']}:")
    output.append(f"   Label: {result['primary_label']}")
    output.append(f"   Confidence: {result['primary_confidence']:.2f}")
    
    output.append(f"\\n📊 Top {len(result['top_predictions'])} Predictions:")
    for i, (label, conf) in enumerate(result['top_predictions'], 1):
        clean_label = label.replace('___', ' - ').replace('_', ' ')
        bar_length = int(conf * 20)  # Scale to 20 characters
        bar = "█" * bar_length + "░" * (20 - bar_length)
        output.append(f"   {i}. {clean_label:40} {conf:6.1%} {bar}")
    
    return "\\n".join(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Improved Plant Disease Detection with Bias Correction")
    parser.add_argument('--input', type=str, required=True, help='Path to image or URL')
    parser.add_argument('--no-correction', action='store_true', help='Disable bias correction')
    parser.add_argument('--top-n', type=int, default=3, help='Show top N predictions')
    parser.add_argument('--compare', action='store_true', help='Show both raw and corrected predictions')
    
    args = parser.parse_args()
    
    try:
        print(f"🌿 Analyzing: {args.input}")
        print("=" * 60)
        
        if args.compare:
            # Show both raw and corrected
            print("\\n📊 RAW MODEL OUTPUT:")
            raw_result = predict(args.input, apply_correction=False, show_top_n=args.top_n)
            print(format_prediction_output(raw_result))
            
            print("\\n🔧 BIAS-CORRECTED OUTPUT:")
            corrected_result = predict(args.input, apply_correction=True, show_top_n=args.top_n)
            print(format_prediction_output(corrected_result))
            
        else:
            # Show only requested output
            apply_correction = not args.no_correction
            result = predict(args.input, apply_correction=apply_correction, show_top_n=args.top_n)
            print(format_prediction_output(result))
            
            if apply_correction:
                print("\\n💡 Tip: Use --no-correction to see raw model output")
                print("💡 Tip: Use --compare to see both raw and corrected predictions")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\\nTroubleshooting:")
        print("- Make sure the image file exists")
        print("- Check that final_model.pt is in the current directory")
        print("- Verify the image is a valid format (JPG, PNG, etc.)")