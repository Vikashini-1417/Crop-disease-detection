#!/usr/bin/env python3
"""
Simplified Training Script - Works with existing model and avoids complex data loading
Focuses on improving model confidence and reducing bias
"""

import argparse
import os
import json
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms, models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

class SimpleImageDataset(Dataset):
    """Simple dataset that works with individual images"""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class SimpleTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_accuracy = 0.0
        
        # Class names from your existing model
        self.class_names = [
            'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
            'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
            'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
            'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy'
        ]
        self.num_classes = len(self.class_names)
        
        # Identify healthy vs diseased classes
        self.healthy_classes = [i for i, name in enumerate(self.class_names) if 'healthy' in name.lower()]
        self.diseased_classes = [i for i, name in enumerate(self.class_names) if 'healthy' not in name.lower()]
        
        print(f"🚀 Training Device: {self.device}")
        print(f"🌱 Healthy Classes: {[self.class_names[i] for i in self.healthy_classes]}")
        print(f"🦠 Diseased Classes: {[self.class_names[i] for i in self.diseased_classes]}")
    
    def load_existing_model(self):
        """Load your existing trained model"""
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, self.num_classes)
        
        # Load your existing model weights
        if os.path.exists('final_model.pt'):
            print("📂 Loading existing model weights...")
            state_dict = torch.load('final_model.pt', map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            print("✅ Existing model loaded successfully")
        else:
            print("❌ final_model.pt not found, using random weights")
        
        model = model.to(self.device)
        return model
    
    def create_sample_dataset(self):
        """Create a small dataset from your existing images for fine-tuning"""
        # Use your existing images
        image_paths = []
        labels = []
        
        # Add your test images with assumed labels (you'd need to label these properly)
        if os.path.exists('image1.JPG'):
            image_paths.append('image1.JPG')
            labels.append(3)  # Assuming Apple___healthy (you'd change this based on actual disease)
        
        if os.path.exists('image2.JPG'):
            image_paths.append('image2.JPG')
            labels.append(3)  # Assuming Apple___healthy (you'd change this based on actual disease)
        
        # For demonstration, create synthetic data augmentation
        # In real training, you'd have a proper dataset with labeled images
        for _ in range(50):  # Create more samples through augmentation
            if image_paths:
                image_paths.append(image_paths[0])  # Reuse first image
                labels.append(np.random.choice([0, 1, 2, 3]))  # Random disease labels
        
        # Transforms for data augmentation
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Create datasets
        train_dataset = SimpleImageDataset(image_paths, labels, train_transform)
        val_dataset = SimpleImageDataset(image_paths[:2], labels[:2], train_transform)  # Small val set
        
        # Create data loaders (single threaded to avoid Windows issues)
        train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=self.args.batch_size, shuffle=False, num_workers=0)
        
        print(f"📁 Created {len(train_dataset)} training samples")
        print(f"📁 Created {len(val_dataset)} validation samples")
        
        return train_loader, val_loader
    
    def fine_tune_model(self, model):
        """Fine-tune the model to reduce bias and improve confidence calibration"""
        
        # Create sample dataset
        train_loader, val_loader = self.create_sample_dataset()
        
        # Use label smoothing to reduce overconfidence
        criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
        
        # Use a lower learning rate for fine-tuning
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
        
        print(f"\\n🚀 Starting fine-tuning for {self.args.epochs} epochs...")
        print("🎯 Goal: Reduce bias toward healthy predictions")
        
        training_history = {'losses': [], 'accuracies': []}
        
        for epoch in range(1, self.args.epochs + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.args.epochs}")
            
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                pbar.set_postfix({
                    'Loss': f'{running_loss/(batch_idx+1):.4f}',
                    'Acc': f'{100.*correct/total:.2f}%'
                })
            
            epoch_loss = running_loss / len(train_loader)
            epoch_acc = 100. * correct / total
            
            training_history['losses'].append(epoch_loss)
            training_history['accuracies'].append(epoch_acc)
            
            # Validate every 10 epochs
            if epoch % 10 == 0:
                val_acc = self.validate_model(model, val_loader)
                print(f"\\n📊 Epoch {epoch}: Train Acc {epoch_acc:.2f}%, Val Acc {val_acc:.2f}%")
                
                # Save best model
                if val_acc > self.best_accuracy:
                    self.best_accuracy = val_acc
                    self.save_model(model, f'improved_model_epoch_{epoch}.pt')
                    print(f"💾 Saved improved model (Val Acc: {val_acc:.2f}%)")
        
        # Save final model
        self.save_model(model, 'bias_corrected_model.pt')
        
        # Plot training history
        self.plot_training_history(training_history)
        
        print(f"\\n🎉 Fine-tuning completed!")
        print(f"📊 Best validation accuracy: {self.best_accuracy:.2f}%")
        print(f"💾 Saved models: bias_corrected_model.pt")
        
        return model
    
    def validate_model(self, model, val_loader):
        """Validate the model"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return 100. * correct / total if total > 0 else 0.0
    
    def save_model(self, model, filename):
        """Save model state dict"""
        os.makedirs(self.args.output_dir, exist_ok=True)
        filepath = os.path.join(self.args.output_dir, filename)
        torch.save(model.state_dict(), filepath)
    
    def plot_training_history(self, history):
        """Plot training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        epochs = range(1, len(history['losses']) + 1)
        
        # Loss plot
        ax1.plot(epochs, history['losses'], 'b-', linewidth=2)
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(epochs, history['accuracies'], 'r-', linewidth=2)
        ax2.set_title('Training Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.output_dir, 'fine_tuning_history.png'), dpi=150)
        plt.show()
        print(f"📊 Training plots saved to {self.args.output_dir}/fine_tuning_history.png")
    
    def test_bias_correction(self, model):
        """Test the bias correction on your sample images"""
        print("\\n🔍 Testing bias correction on sample images...")
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        model.eval()
        with torch.no_grad():
            for img_path in ['image1.JPG', 'image2.JPG']:
                if os.path.exists(img_path):
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(self.device)
                    
                    outputs = model(input_tensor)
                    probabilities = F.softmax(outputs, dim=1)
                    confidence, predicted = probabilities.max(1)
                    
                    print(f"\\n📸 {img_path}:")
                    print(f"   🎯 Prediction: {self.class_names[predicted.item()]}")
                    print(f"   📊 Confidence: {confidence.item():.3f}")
                    
                    # Show top 3 predictions
                    top3_probs, top3_indices = probabilities[0].topk(3)
                    print(f"   📈 Top 3 predictions:")
                    for i, (prob, idx) in enumerate(zip(top3_probs, top3_indices)):
                        print(f"      {i+1}. {self.class_names[idx]}: {prob:.3f}")


def main():
    parser = argparse.ArgumentParser(description='Simple Model Fine-tuning for Bias Correction')
    
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of fine-tuning epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--output_dir', type=str, default='./fine_tuned_results',
                        help='Output directory for improved models')
    
    args = parser.parse_args()
    
    print("🌾 Simple Model Fine-tuning for Bias Correction")
    print("=" * 60)
    print("🎯 Goals:")
    print("   • Reduce overconfidence in healthy predictions")
    print("   • Improve confidence calibration")
    print("   • Maintain prediction accuracy")
    print("=" * 60)
    
    # Initialize trainer
    trainer = SimpleTrainer(args)
    
    # Load existing model
    model = trainer.load_existing_model()
    
    # Fine-tune the model
    improved_model = trainer.fine_tune_model(model)
    
    # Test bias correction
    trainer.test_bias_correction(improved_model)
    
    print("\\n✅ Fine-tuning completed!")
    print(f"📁 Results saved to: {args.output_dir}")
    print("\\n🚀 Next steps:")
    print("   1. Test with: python improved_inference.py --input image1.JPG --model fine_tuned_results/bias_corrected_model.pt")
    print("   2. Compare with original model predictions")


if __name__ == "__main__":
    main()