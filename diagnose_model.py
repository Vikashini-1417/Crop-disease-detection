#!/usr/bin/env python3
"""
Model Diagnosis Script - Analyze model predictions and confidence scores
"""

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the model
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot", 
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy"
]

def load_model():
    """Load the trained model"""
    model = models.mobilenet_v3_large()
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load("final_model.pt", map_location="cpu"))
    model.eval()
    return model

def preprocess_image(image_path):
    """Preprocess image for model input"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)

def analyze_predictions(model, image_path):
    """Analyze model predictions in detail"""
    print(f"\\n🔍 Analyzing: {image_path}")
    print("=" * 50)
    
    # Get model output
    img_tensor = preprocess_image(image_path)
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs[0], dim=0)
        
    # Get top 5 predictions
    top5_probs, top5_indices = torch.topk(probabilities, 5)
    
    print("🏆 Top 5 Predictions:")
    for i, (prob, idx) in enumerate(zip(top5_probs, top5_indices)):
        class_name = CLASS_NAMES[idx.item()]
        confidence = prob.item() * 100
        print(f"  {i+1}. {class_name}: {confidence:.2f}%")
    
    # Show all class probabilities
    print("\\n📊 All Class Probabilities:")
    for i, (class_name, prob) in enumerate(zip(CLASS_NAMES, probabilities)):
        confidence = prob.item() * 100
        bar = "█" * int(confidence // 2)  # Visual bar
        print(f"  {class_name:45} {confidence:6.2f}% {bar}")
    
    # Check for potential issues
    print("\\n⚠️  Potential Issues:")
    max_prob = torch.max(probabilities).item()
    if max_prob > 0.9:
        print(f"  - Very high confidence ({max_prob*100:.1f}%) might indicate overconfident model")
    
    healthy_classes = [i for i, name in enumerate(CLASS_NAMES) if 'healthy' in name.lower()]
    healthy_prob_sum = sum(probabilities[i].item() for i in healthy_classes)
    if healthy_prob_sum > 0.8:
        print(f"  - High bias toward 'healthy' classes ({healthy_prob_sum*100:.1f}%)")
    
    return probabilities

def compare_images():
    """Compare predictions for both sample images"""
    model = load_model()
    
    print("🌿 CROP DISEASE MODEL DIAGNOSIS")
    print("=" * 60)
    
    # Analyze both sample images
    prob1 = analyze_predictions(model, "image1.JPG")
    prob2 = analyze_predictions(model, "image2.JPG")
    
    # Compare the two
    print("\\n🔄 Comparison:")
    print("=" * 50)
    print(f"Image1 prediction: {CLASS_NAMES[torch.argmax(prob1)]}")
    print(f"Image2 prediction: {CLASS_NAMES[torch.argmax(prob2)]}")
    
    # Check if predictions are too similar
    similarity = F.cosine_similarity(prob1, prob2, dim=0)
    print(f"Prediction similarity: {similarity.item():.3f}")
    
    if similarity > 0.95:
        print("⚠️  WARNING: Predictions are very similar - model might be biased!")
    
    return model, prob1, prob2

def suggest_fixes():
    """Suggest fixes for the model issues"""
    print("\\n🛠️  SUGGESTED FIXES:")
    print("=" * 50)
    
    print("1. 📊 DATA ISSUES:")
    print("   - Check if training data has too many 'healthy' samples")
    print("   - Ensure balanced dataset (equal samples per class)")
    print("   - Verify image labels are correct")
    
    print("\\n2. 🎯 MODEL TRAINING:")
    print("   - Use class weights to handle imbalanced data")
    print("   - Train for more epochs with lower learning rate")
    print("   - Add more data augmentation")
    print("   - Use focal loss instead of cross-entropy")
    
    print("\\n3. 🔧 QUICK FIXES:")
    print("   - Retrain with enhanced_training.py --use_class_weights")
    print("   - Use ensemble of multiple models")
    print("   - Apply post-processing to reduce healthy bias")
    
    print("\\n4. 📈 ENHANCED TRAINING COMMAND:")
    print("   python enhanced_training.py \\\\")
    print("     --data_path 'path/to/balanced/dataset' \\\\")
    print("     --use_class_weights \\\\")
    print("     --label_smoothing 0.2 \\\\")
    print("     --epochs 100 \\\\")
    print("     --model_name efficientnet_b0")

def create_bias_correction():
    """Create a simple bias correction for the current model"""
    print("\\n🎯 CREATING BIAS CORRECTION...")
    
    # Simple approach: reduce confidence for healthy classes
    healthy_indices = [i for i, name in enumerate(CLASS_NAMES) if 'healthy' in name.lower()]
    
    correction_code = '''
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
'''
    
    with open("bias_correction.py", "w") as f:
        f.write(correction_code)
    
    print("✅ Bias correction code saved to 'bias_correction.py'")

if __name__ == "__main__":
    try:
        model, prob1, prob2 = compare_images()
        suggest_fixes()
        create_bias_correction()
        
        print("\\n✅ DIAGNOSIS COMPLETE!")
        print("Check the analysis above to understand your model's issues.")
        
    except Exception as e:
        print(f"❌ Error during diagnosis: {e}")
        print("Make sure you're in the correct directory with final_model.pt and image files.")