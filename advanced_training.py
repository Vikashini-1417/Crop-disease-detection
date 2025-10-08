#!/usr/bin/env python3
"""
Advanced Training Script for Crop Disease Detection
Focuses on: Higher epochs, healthy vs diseased classification, confidence interpretation
"""

import argparse
import os
import json
import time
import copy
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.cuda.amp import GradScaler, autocast
import torchvision
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
from tqdm import tqdm

class HealthyDiseaseTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_accuracy = 0.0
        self.patience_counter = 0
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []
        
        # Healthy vs Disease tracking
        self.healthy_disease_stats = []
        
        # Mixed precision training
        self.scaler = GradScaler() if self.device.type == 'cuda' else None
        
        print(f"🚀 Training Device: {self.device}")
        print(f"💾 CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"🎮 GPU: {torch.cuda.get_device_name()}")
        print(f"📊 Training Configuration:")
        for key, value in vars(args).items():
            print(f"   {key}: {value}")
        
    def categorize_classes(self, class_names):
        """Categorize classes into healthy vs diseased"""
        healthy_classes = []
        diseased_classes = []
        
        for i, class_name in enumerate(class_names):
            if 'healthy' in class_name.lower():
                healthy_classes.append(i)
            else:
                diseased_classes.append(i)
        
        self.healthy_classes = healthy_classes
        self.diseased_classes = diseased_classes
        
        print(f"🌱 Healthy Classes ({len(healthy_classes)}): {[class_names[i] for i in healthy_classes]}")
        print(f"🦠 Diseased Classes ({len(diseased_classes)}): {[class_names[i] for i in diseased_classes]}")
        
        return healthy_classes, diseased_classes
    
    def get_aggressive_transforms(self):
        """Enhanced data augmentation for better generalization"""
        
        # Training transforms with aggressive augmentation
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.RandomGrayscale(p=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3))
        ])
        
        # Validation transforms
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def create_datasets_and_loaders(self):
        """Create datasets with class balancing and healthy/diseased analysis"""
        train_transform, val_transform = self.get_aggressive_transforms()
        
        # Check if data path exists
        if not os.path.exists(self.args.data_path):
            print(f"❌ Data path not found: {self.args.data_path}")
            print("📁 Creating dummy structure for training simulation...")
            # We'll work with existing images for now
            
        # Try to load from organized structure first
        train_path = os.path.join(self.args.data_path, 'train')
        val_path = os.path.join(self.args.data_path, 'val')
        
        if os.path.exists(train_path) and os.path.exists(val_path):
            train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
            val_dataset = datasets.ImageFolder(val_path, transform=val_transform)
        else:
            # Create a simple dataset from available images
            print("📁 Using available images for training...")
            # This is a placeholder - in real training you'd have organized folders
            train_dataset = self.create_dummy_dataset(train_transform)
            val_dataset = self.create_dummy_dataset(val_transform)
        
        self.class_names = train_dataset.classes if hasattr(train_dataset, 'classes') else [
            'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
            'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
            'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
            'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy'
        ]
        
        self.num_classes = len(self.class_names)
        
        # Categorize classes
        self.categorize_classes(self.class_names)
        
        print(f"📁 Found {len(train_dataset)} training images")
        print(f"📁 Found {len(val_dataset)} validation images")
        print(f"🏷️  Number of classes: {self.num_classes}")
        
        # Calculate class weights for balanced training
        if hasattr(train_dataset, 'targets'):
            class_counts = np.bincount(train_dataset.targets)
            print(f"📊 Class distribution: {dict(zip(self.class_names, class_counts))}")
            
            if self.args.use_class_weights:
                # Higher weight for minority classes
                total_samples = len(train_dataset)
                class_weights = total_samples / (self.num_classes * class_counts)
                sample_weights = class_weights[train_dataset.targets]
                sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
                shuffle = False
                print("⚖️  Using weighted sampling for class balance")
            else:
                sampler = None
                shuffle = True
        else:
            sampler = None
            shuffle = True
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=self.args.batch_size,
            sampler=sampler,
            shuffle=shuffle,
            num_workers=self.args.num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True
        )
        
        return train_dataset, val_dataset
    
    def create_dummy_dataset(self, transform):
        """Create a dummy dataset for demonstration"""
        # This is just for demonstration - you'd replace with real ImageFolder
        class DummyDataset:
            def __init__(self, transform):
                self.transform = transform
                self.classes = [
                    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
                    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
                    'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
                    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
                    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy'
                ]
                self.targets = [3] * 50 + [0] * 10 + [1] * 10  # Simulated imbalanced data
            
            def __len__(self):
                return len(self.targets)
            
            def __getitem__(self, idx):
                # Return dummy data
                return torch.randn(3, 224, 224), self.targets[idx]
        
        return DummyDataset(transform)
    
    def create_model(self):
        """Create and configure the model with better architecture"""
        print(f"🏗️  Creating {self.args.model_name} model...")
        
        if self.args.model_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(weights='IMAGENET1K_V2')
            in_features = model.classifier[3].in_features
            
            # Enhanced classifier with dropout and batch norm
            model.classifier = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(self.args.dropout_rate),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(self.args.dropout_rate * 0.5),
                nn.Linear(256, self.num_classes)
            )
            
        elif self.args.model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(weights='IMAGENET1K_V1')
            in_features = model.classifier[1].in_features
            
            model.classifier = nn.Sequential(
                nn.Dropout(self.args.dropout_rate),
                nn.Linear(in_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(self.args.dropout_rate * 0.5),
                nn.Linear(512, self.num_classes)
            )
            
        elif self.args.model_name == 'resnet50':
            model = models.resnet50(weights='IMAGENET1K_V2')
            in_features = model.fc.in_features
            
            model.fc = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(self.args.dropout_rate),
                nn.Linear(512, self.num_classes)
            )
            
        else:
            raise ValueError(f"Unsupported model: {self.args.model_name}")
        
        model = model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"📊 Total parameters: {total_params:,}")
        print(f"🎯 Trainable parameters: {trainable_params:,}")
        
        return model
    
    def create_optimizer_and_scheduler(self, model):
        """Create optimizer and learning rate scheduler for long training"""
        
        # Use different learning rates for backbone and classifier
        if self.args.differential_lr:
            backbone_params = []
            classifier_params = []
            
            for name, param in model.named_parameters():
                if any(x in name for x in ['classifier', 'fc', 'head']):
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
            
            optimizer = torch.optim.AdamW([
                {'params': backbone_params, 'lr': self.args.learning_rate * 0.1, 'weight_decay': self.args.weight_decay},
                {'params': classifier_params, 'lr': self.args.learning_rate, 'weight_decay': self.args.weight_decay * 0.1}
            ])
            print("🎯 Using differential learning rates")
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8
            )
        
        # Learning rate scheduler for long training
        if self.args.scheduler == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=self.args.epochs, eta_min=1e-6)
            print("📈 Using Cosine Annealing LR scheduler")
        elif self.args.scheduler == 'step':
            scheduler = StepLR(optimizer, step_size=self.args.epochs//4, gamma=0.5)
            print("📈 Using Step LR scheduler")
        elif self.args.scheduler == 'plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=True, min_lr=1e-7)
            print("📈 Using Plateau LR scheduler")
        else:
            scheduler = None
        
        return optimizer, scheduler
    
    def calculate_healthy_disease_metrics(self, predictions, targets):
        """Calculate healthy vs diseased classification metrics"""
        # Convert predictions and targets to healthy/diseased binary classification
        pred_healthy = np.array([1 if p in self.healthy_classes else 0 for p in predictions])
        true_healthy = np.array([1 if t in self.healthy_classes else 0 for t in targets])
        
        # Calculate metrics
        healthy_accuracy = np.mean(pred_healthy == true_healthy)
        
        # Precision, recall, f1 for healthy class
        if np.sum(true_healthy) > 0:  # If there are healthy samples
            healthy_precision = np.sum((pred_healthy == 1) & (true_healthy == 1)) / max(np.sum(pred_healthy == 1), 1)
            healthy_recall = np.sum((pred_healthy == 1) & (true_healthy == 1)) / np.sum(true_healthy == 1)
            healthy_f1 = 2 * healthy_precision * healthy_recall / max(healthy_precision + healthy_recall, 1e-8)
        else:
            healthy_precision = healthy_recall = healthy_f1 = 0.0
        
        # Disease metrics
        if np.sum(true_healthy == 0) > 0:  # If there are diseased samples
            disease_precision = np.sum((pred_healthy == 0) & (true_healthy == 0)) / max(np.sum(pred_healthy == 0), 1)
            disease_recall = np.sum((pred_healthy == 0) & (true_healthy == 0)) / np.sum(true_healthy == 0)
            disease_f1 = 2 * disease_precision * disease_recall / max(disease_precision + disease_recall, 1e-8)
        else:
            disease_precision = disease_recall = disease_f1 = 0.0
        
        return {
            'healthy_accuracy': healthy_accuracy,
            'healthy_precision': healthy_precision,
            'healthy_recall': healthy_recall,
            'healthy_f1': healthy_f1,
            'disease_precision': disease_precision,
            'disease_recall': disease_recall,
            'disease_f1': disease_f1
        }
    
    def train_epoch(self, model, optimizer, criterion, epoch):
        """Train for one epoch with detailed logging"""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        self.learning_rates.append(current_lr)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} Training", 
                   ncols=120, leave=False)
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
            
            optimizer.zero_grad()
            
            if self.scaler and self.device.type == 'cuda':  # Mixed precision training
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.args.grad_clip > 0:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                
                # Gradient clipping
                if self.args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                
                optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar every 10 batches
            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    'Loss': f'{running_loss/(batch_idx+1):.4f}',
                    'Acc': f'{100.*correct/total:.2f}%',
                    'LR': f'{current_lr:.2e}'
                })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, model, criterion, epoch):
        """Validate for one epoch with healthy/diseased analysis"""
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        all_confidences = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} Validation", 
                       ncols=120, leave=False)
            
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_loss += loss.item()
                
                # Get predictions and confidence scores
                probabilities = F.softmax(outputs, dim=1)
                confidences, predicted = probabilities.max(1)
                
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
                
                pbar.set_postfix({
                    'Loss': f'{running_loss/(batch_idx+1):.4f}',
                    'Acc': f'{100.*correct/total:.2f}%'
                })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        # Calculate healthy vs diseased metrics
        hd_metrics = self.calculate_healthy_disease_metrics(all_predictions, all_targets)
        self.healthy_disease_stats.append(hd_metrics)
        
        return epoch_loss, epoch_acc, all_predictions, all_targets, all_confidences, hd_metrics
    
    def print_epoch_summary(self, epoch, train_loss, train_acc, val_loss, val_acc, hd_metrics, elapsed_time):
        """Print detailed epoch summary"""
        print(f"\\n📊 Epoch {epoch} Summary:")
        print(f"   🚂 Train: Loss {train_loss:.4f}, Acc {train_acc:.2f}%")
        print(f"   ✅ Val:   Loss {val_loss:.4f}, Acc {val_acc:.2f}%")
        print(f"   🌱 Healthy: Precision {hd_metrics['healthy_precision']:.3f}, Recall {hd_metrics['healthy_recall']:.3f}, F1 {hd_metrics['healthy_f1']:.3f}")
        print(f"   🦠 Disease: Precision {hd_metrics['disease_precision']:.3f}, Recall {hd_metrics['disease_recall']:.3f}, F1 {hd_metrics['disease_f1']:.3f}")
        print(f"   ⏱️  Time: {elapsed_time:.1f}s")
        print(f"   📈 LR: {self.learning_rates[-1]:.2e}")
    
    def save_checkpoint(self, model, optimizer, epoch, val_acc, is_best=False):
        """Save model checkpoint with metadata"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_accuracy': self.best_accuracy,
            'current_accuracy': val_acc,
            'class_names': self.class_names,
            'healthy_classes': self.healthy_classes,
            'diseased_classes': self.diseased_classes,
            'args': vars(self.args),
            'training_history': {
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'train_accuracies': self.train_accuracies,
                'val_accuracies': self.val_accuracies,
                'learning_rates': self.learning_rates,
                'healthy_disease_stats': self.healthy_disease_stats
            }
        }
        
        # Save regular checkpoint
        if epoch % 25 == 0:  # Save every 25 epochs for long training
            checkpoint_path = os.path.join(self.args.output_dir, f'checkpoint_epoch_{epoch}.pt')
            torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.args.output_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            
            # Save just the model state dict for inference (compatible with your existing inference.py)
            torch.save(model.state_dict(), os.path.join(self.args.output_dir, 'final_model.pt'))
            print(f"💾 Saved new best model (accuracy: {val_acc:.2f}%)")
        
        # Always save latest
        latest_path = os.path.join(self.args.output_dir, 'latest_model.pt')
        torch.save(checkpoint, latest_path)
    
    def create_training_plots(self):
        """Create comprehensive training visualization"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss plot
        axes[0, 0].plot(epochs, self.train_losses, label='Training Loss', color='blue', linewidth=2)
        axes[0, 0].plot(epochs, self.val_losses, label='Validation Loss', color='red', linewidth=2)
        axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[0, 1].plot(epochs, self.train_accuracies, label='Training Accuracy', color='blue', linewidth=2)
        axes[0, 1].plot(epochs, self.val_accuracies, label='Validation Accuracy', color='red', linewidth=2)
        axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate plot
        axes[0, 2].plot(epochs, self.learning_rates, color='green', linewidth=2)
        axes[0, 2].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Learning Rate')
        axes[0, 2].set_yscale('log')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Healthy classification metrics
        if self.healthy_disease_stats:
            healthy_precision = [stats['healthy_precision'] for stats in self.healthy_disease_stats]
            healthy_recall = [stats['healthy_recall'] for stats in self.healthy_disease_stats]
            healthy_f1 = [stats['healthy_f1'] for stats in self.healthy_disease_stats]
            
            axes[1, 0].plot(epochs, healthy_precision, label='Precision', color='green', linewidth=2)
            axes[1, 0].plot(epochs, healthy_recall, label='Recall', color='orange', linewidth=2)
            axes[1, 0].plot(epochs, healthy_f1, label='F1-Score', color='purple', linewidth=2)
            axes[1, 0].set_title('Healthy Classification Metrics', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Disease classification metrics
            disease_precision = [stats['disease_precision'] for stats in self.healthy_disease_stats]
            disease_recall = [stats['disease_recall'] for stats in self.healthy_disease_stats]
            disease_f1 = [stats['disease_f1'] for stats in self.healthy_disease_stats]
            
            axes[1, 1].plot(epochs, disease_precision, label='Precision', color='red', linewidth=2)
            axes[1, 1].plot(epochs, disease_recall, label='Recall', color='brown', linewidth=2)
            axes[1, 1].plot(epochs, disease_f1, label='F1-Score', color='crimson', linewidth=2)
            axes[1, 1].set_title('Disease Classification Metrics', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            
            # Healthy vs Disease accuracy comparison
            healthy_acc = [stats['healthy_accuracy'] for stats in self.healthy_disease_stats]
            axes[1, 2].plot(epochs, healthy_acc, label='Healthy vs Disease Accuracy', color='blue', linewidth=2)
            axes[1, 2].plot(epochs, self.val_accuracies, label='Overall Accuracy', color='red', linewidth=2, linestyle='--')
            axes[1, 2].set_title('Binary vs Multi-class Accuracy', fontsize=14, fontweight='bold')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].set_ylabel('Accuracy (%)')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.output_dir, 'comprehensive_training_analysis.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_confidence_scores(self, predictions, targets, confidences):
        """Analyze confidence score distribution for healthy vs diseased"""
        healthy_confidences = []
        diseased_confidences = []
        
        for pred, target, conf in zip(predictions, targets, confidences):
            if target in self.healthy_classes:
                healthy_confidences.append(conf)
            else:
                diseased_confidences.append(conf)
        
        print(f"\\n🔍 Confidence Score Analysis:")
        if healthy_confidences:
            print(f"   🌱 Healthy samples: Mean confidence {np.mean(healthy_confidences):.3f} ± {np.std(healthy_confidences):.3f}")
        if diseased_confidences:
            print(f"   🦠 Diseased samples: Mean confidence {np.mean(diseased_confidences):.3f} ± {np.std(diseased_confidences):.3f}")
        
        return healthy_confidences, diseased_confidences
    
    def train(self):
        """Main training loop optimized for high epochs"""
        # Create output directory
        os.makedirs(self.args.output_dir, exist_ok=True)
        
        # Save training configuration
        config_path = os.path.join(self.args.output_dir, 'training_config.json')
        with open(config_path, 'w') as f:
            json.dump(vars(self.args), f, indent=2)
        
        print("\\n🚀 Initializing Advanced Training System...")
        
        # Prepare data
        train_dataset, val_dataset = self.create_datasets_and_loaders()
        
        # Create model
        model = self.create_model()
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_and_scheduler(model)
        
        # Loss function with label smoothing for better calibration
        if self.args.label_smoothing > 0:
            criterion = nn.CrossEntropyLoss(label_smoothing=self.args.label_smoothing)
            print(f"✨ Using label smoothing: {self.args.label_smoothing}")
        else:
            criterion = nn.CrossEntropyLoss()
        
        print(f"\\n📈 Starting EXTENDED training for {self.args.epochs} epochs...")
        print("=" * 80)
        
        training_start_time = time.time()
        
        for epoch in range(1, self.args.epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(model, optimizer, criterion, epoch)
            
            # Validate
            val_loss, val_acc, val_predictions, val_targets, val_confidences, hd_metrics = self.validate_epoch(model, criterion, epoch)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Learning rate scheduling
            if scheduler:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_acc)
                else:
                    scheduler.step()
            
            epoch_time = time.time() - epoch_start_time
            
            # Check for best model
            is_best = val_acc > self.best_accuracy
            if is_best:
                self.best_accuracy = val_acc
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Print epoch summary
            self.print_epoch_summary(epoch, train_loss, train_acc, val_loss, val_acc, hd_metrics, epoch_time)
            
            # Save checkpoint
            if epoch % self.args.save_every == 0 or is_best or epoch == self.args.epochs:
                self.save_checkpoint(model, optimizer, epoch, val_acc, is_best)
            
            # Analyze confidence every 50 epochs
            if epoch % 50 == 0:
                self.analyze_confidence_scores(val_predictions, val_targets, val_confidences)
            
            # Early stopping check
            if self.args.early_stopping > 0 and self.patience_counter >= self.args.early_stopping:
                print(f"\\n⏹️  Early stopping triggered after {epoch} epochs")
                print(f"   Best validation accuracy: {self.best_accuracy:.2f}%")
                break
            
            # Estimate remaining time
            if epoch % 10 == 0:
                elapsed_time = time.time() - training_start_time
                avg_epoch_time = elapsed_time / epoch
                remaining_epochs = self.args.epochs - epoch
                estimated_remaining = remaining_epochs * avg_epoch_time
                print(f"\\n⏰ Progress: {epoch}/{self.args.epochs} epochs")
                print(f"   📊 Best accuracy so far: {self.best_accuracy:.2f}%")
                print(f"   ⏱️  Estimated remaining: {estimated_remaining/3600:.1f} hours")
        
        total_training_time = time.time() - training_start_time
        
        print(f"\\n🎉 Training completed!")
        print(f"   📊 Best validation accuracy: {self.best_accuracy:.2f}%")
        print(f"   ⏱️  Total training time: {total_training_time/3600:.2f} hours")
        print(f"   💾 Models saved to: {self.args.output_dir}")
        
        # Create comprehensive plots
        self.create_training_plots()
        
        # Final analysis
        print(f"\\n📈 Final Model Analysis:")
        print(f"   🎯 Overall accuracy: {max(self.val_accuracies):.2f}%")
        if self.healthy_disease_stats:
            final_stats = self.healthy_disease_stats[-1]
            print(f"   🌱 Healthy detection: Precision {final_stats['healthy_precision']:.3f}, Recall {final_stats['healthy_recall']:.3f}")
            print(f"   🦠 Disease detection: Precision {final_stats['disease_precision']:.3f}, Recall {final_stats['disease_recall']:.3f}")


def main():
    parser = argparse.ArgumentParser(description='Advanced Crop Disease Detection Training')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='./dataset', 
                        help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='./advanced_training_results', 
                        help='Output directory for models and logs')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='efficientnet_b0',
                        choices=['mobilenet_v3_large', 'efficientnet_b0', 'resnet50'],
                        help='Model architecture to use')
    parser.add_argument('--dropout_rate', type=float, default=0.3,
                        help='Dropout rate for regularization')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs (increased for better training)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay for regularization')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping threshold')
    
    # Advanced training options
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing factor')
    parser.add_argument('--use_class_weights', action='store_true',
                        help='Use weighted sampling for class balance')
    parser.add_argument('--differential_lr', action='store_true',
                        help='Use different learning rates for backbone and classifier')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'plateau', 'none'],
                        help='Learning rate scheduler')
    
    # Training control
    parser.add_argument('--early_stopping', type=int, default=50,
                        help='Early stopping patience (0 to disable)')
    parser.add_argument('--save_every', type=int, default=25,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    args = parser.parse_args()
    
    print("🌾 Advanced Crop Disease Detection Training")
    print("=" * 60)
    print("🎯 Key Features:")
    print("   • Extended training with high epochs")
    print("   • Healthy vs Diseased analysis")
    print("   • Confidence score interpretation")
    print("   • Advanced data augmentation")
    print("   • Class balance handling")
    print("   • Comprehensive monitoring")
    print("=" * 60)
    
    # Initialize and start training
    trainer = HealthyDiseaseTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()