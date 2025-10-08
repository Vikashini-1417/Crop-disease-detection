#!/usr/bin/env python3
"""
Quick Confidence Recalibration Tool
Improves model confidence without full retraining
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import json

class ConfidenceRecalibrator:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Class names from your model
        self.class_names = [
            'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
            'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
            'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
            'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy'
        ]
        
        # Identify healthy vs diseased classes
        self.healthy_classes = [i for i, name in enumerate(self.class_names) if 'healthy' in name.lower()]
        self.diseased_classes = [i for i, name in enumerate(self.class_names) if 'healthy' not in name.lower()]
        
        print(f"🚀 Device: {self.device}")
        print(f"🌱 Healthy Classes ({len(self.healthy_classes)}): {[self.class_names[i] for i in self.healthy_classes]}")
        print(f"🦠 Diseased Classes ({len(self.diseased_classes)}): {[self.class_names[i] for i in self.diseased_classes]}")
    
    def load_model(self):
        """Load your existing model"""
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(self.class_names))
        
        if os.path.exists('final_model.pt'):
            print("📂 Loading model from final_model.pt...")
            state_dict = torch.load('final_model.pt', map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            print("✅ Model loaded successfully")
        else:
            print("❌ final_model.pt not found!")
            return None
        
        model = model.to(self.device)
        model.eval()
        return model
    
    def get_transform(self):
        """Get image preprocessing transform"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def analyze_model_bias(self, model):
        """Analyze model bias using available images"""
        transform = self.get_transform()
        predictions_data = []
        
        print("\\n🔍 Analyzing model bias...")
        
        with torch.no_grad():
            for img_path in ['image1.JPG', 'image2.JPG']:
                if os.path.exists(img_path):
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(self.device)
                    
                    outputs = model(input_tensor)
                    probabilities = F.softmax(outputs, dim=1)
                    
                    predictions_data.append({
                        'image': img_path,
                        'probabilities': probabilities[0].cpu().numpy(),
                        'raw_outputs': outputs[0].cpu().numpy()
                    })
        
        return predictions_data
    
    def calculate_bias_metrics(self, predictions_data):
        """Calculate bias toward healthy classes"""
        healthy_bias_scores = []
        
        for pred_data in predictions_data:
            probs = pred_data['probabilities']
            
            # Calculate bias toward healthy classes
            healthy_prob_sum = sum(probs[i] for i in self.healthy_classes)
            diseased_prob_sum = sum(probs[i] for i in self.diseased_classes)
            
            bias_score = healthy_prob_sum / (healthy_prob_sum + diseased_prob_sum)
            healthy_bias_scores.append(bias_score)
            
            print(f"\\n📊 {pred_data['image']} Analysis:")
            print(f"   🌱 Healthy probability sum: {healthy_prob_sum:.3f}")
            print(f"   🦠 Diseased probability sum: {diseased_prob_sum:.3f}")
            print(f"   ⚖️  Healthy bias score: {bias_score:.3f}")
            
            # Show top predictions
            top_indices = np.argsort(probs)[::-1][:3]
            print(f"   📈 Top 3 predictions:")
            for i, idx in enumerate(top_indices):
                print(f"      {i+1}. {self.class_names[idx]}: {probs[idx]:.3f}")
        
        avg_bias = np.mean(healthy_bias_scores)
        print(f"\\n📊 Overall Analysis:")
        print(f"   ⚖️  Average healthy bias: {avg_bias:.3f}")
        print(f"   🎯 Ideal bias (balanced): 0.333 (33% healthy, 67% diseased)")
        
        if avg_bias > 0.7:
            print(f"   ❌ HIGH BIAS toward healthy predictions detected!")
        elif avg_bias > 0.5:
            print(f"   ⚠️  Moderate bias toward healthy predictions")
        else:
            print(f"   ✅ Relatively balanced predictions")
        
        return avg_bias, healthy_bias_scores
    
    def create_calibration_function(self, bias_score):
        """Create a calibration function to reduce bias"""
        if bias_score > 0.7:
            healthy_reduction = 0.6  # Reduce healthy confidence by 60%
            diseased_boost = 1.3     # Boost diseased confidence by 30%
        elif bias_score > 0.5:
            healthy_reduction = 0.4  # Reduce healthy confidence by 40%
            diseased_boost = 1.2     # Boost diseased confidence by 20%
        else:
            healthy_reduction = 0.8  # Small reduction
            diseased_boost = 1.1     # Small boost
        
        def calibrate_probabilities(probabilities):
            """Apply calibration to probability vector"""
            probs = probabilities.copy()
            
            # Reduce healthy class probabilities
            for i in self.healthy_classes:
                probs[i] *= healthy_reduction
            
            # Boost diseased class probabilities
            for i in self.diseased_classes:
                probs[i] *= diseased_boost
            
            # Renormalize to sum to 1
            probs = probs / np.sum(probs)
            
            return probs
        
        print(f"\\n🔧 Created calibration function:")
        print(f"   🌱 Healthy reduction factor: {healthy_reduction:.2f}")
        print(f"   🦠 Diseased boost factor: {diseased_boost:.2f}")
        
        return calibrate_probabilities
    
    def test_calibration(self, model, calibration_function):
        """Test the calibration on sample images"""
        transform = self.get_transform()
        
        print("\\n🧪 Testing calibration on sample images...")
        
        with torch.no_grad():
            for img_path in ['image1.JPG', 'image2.JPG']:
                if os.path.exists(img_path):
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(self.device)
                    
                    outputs = model(input_tensor)
                    original_probs = F.softmax(outputs, dim=1)[0].cpu().numpy()
                    calibrated_probs = calibration_function(original_probs)
                    
                    print(f"\\n📸 {img_path}:")
                    
                    # Original prediction
                    orig_pred_idx = np.argmax(original_probs)
                    print(f"   🔴 Original: {self.class_names[orig_pred_idx]} ({original_probs[orig_pred_idx]:.3f})")
                    
                    # Calibrated prediction
                    cal_pred_idx = np.argmax(calibrated_probs)
                    print(f"   🟢 Calibrated: {self.class_names[cal_pred_idx]} ({calibrated_probs[cal_pred_idx]:.3f})")
                    
                    # Show improvement in balance
                    orig_healthy_sum = sum(original_probs[i] for i in self.healthy_classes)
                    cal_healthy_sum = sum(calibrated_probs[i] for i in self.healthy_classes)
                    
                    print(f"   📊 Healthy probability: {orig_healthy_sum:.3f} → {cal_healthy_sum:.3f}")
                    
                    # Top 3 calibrated predictions
                    top_indices = np.argsort(calibrated_probs)[::-1][:3]
                    print(f"   📈 Top 3 calibrated predictions:")
                    for i, idx in enumerate(top_indices):
                        print(f"      {i+1}. {self.class_names[idx]}: {calibrated_probs[idx]:.3f}")
    
    def save_calibration_config(self, bias_score, output_file='calibration_config.json'):
        """Save calibration configuration"""
        if bias_score > 0.7:
            config = {'healthy_reduction': 0.6, 'diseased_boost': 1.3}
        elif bias_score > 0.5:
            config = {'healthy_reduction': 0.4, 'diseased_boost': 1.2}
        else:
            config = {'healthy_reduction': 0.8, 'diseased_boost': 1.1}
        
        config.update({
            'bias_score': bias_score,
            'healthy_classes': self.healthy_classes,
            'diseased_classes': self.diseased_classes,
            'class_names': self.class_names
        })
        
        with open(output_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"\\n💾 Calibration config saved to: {output_file}")
        return config
    
    def run_analysis(self):
        """Run complete bias analysis and calibration"""
        print("🌾 Model Confidence Recalibration Tool")
        print("=" * 50)
        
        # Load model
        model = self.load_model()
        if model is None:
            return
        
        # Analyze bias
        predictions_data = self.analyze_model_bias(model)
        bias_score, bias_scores = self.calculate_bias_metrics(predictions_data)
        
        # Create calibration function
        calibration_function = self.create_calibration_function(bias_score)
        
        # Test calibration
        self.test_calibration(model, calibration_function)
        
        # Save configuration
        config = self.save_calibration_config(bias_score)
        
        print("\\n🎉 Analysis completed!")
        print("\\n🚀 Next steps:")
        print("   1. Use improved_inference.py (already includes bias correction)")
        print("   2. Apply calibration in your web app")
        print("   3. Consider full retraining for permanent improvement")
        
        return config


def main():
    recalibrator = ConfidenceRecalibrator()
    config = recalibrator.run_analysis()

if __name__ == "__main__":
    main()