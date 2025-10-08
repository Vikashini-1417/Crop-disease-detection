#!/usr/bin/env python3
"""
Enhanced Training Script for Crop Disease Detection
Features: Advanced data augmentation, learning rate scheduling, early stopping,
model ensemble, mixed precision training, and comprehensive evaluation.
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
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
import torchvision
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm

class AdvancedTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_accuracy = 0.0
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        # Mixed precision training
        self.scaler = GradScaler() if self.device.type == 'cuda' else None
        
        print(f"🚀 Training on: {self.device}")
        print(f"📊 Configuration: {vars(args)}")
        
    def get_data_transforms(self):
        """Enhanced data augmentation for better generalization"""
        
        # Training transforms with aggressive augmentation
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
            ], p=0.3),
            transforms.RandomApply([
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1))
            ], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            # Additional augmentation
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33), ratio=(0.3, 3.3))
        ])
        
        # Validation transforms (minimal)
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Test-time augmentation transforms
        tta_transforms = [
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        ]
        
        return train_transform, val_transform, tta_transforms
    
    def create_datasets_and_loaders(self):
        """Create datasets with class balancing"""
        train_transform, val_transform, self.tta_transforms = self.get_data_transforms()
        
        # Load datasets
        train_dataset = datasets.ImageFolder(
            os.path.join(self.args.data_path, 'train'),
            transform=train_transform
        )
        val_dataset = datasets.ImageFolder(
            os.path.join(self.args.data_path, 'val'),
            transform=val_transform
        )
        
        self.class_names = train_dataset.classes
        self.num_classes = len(self.class_names)
        
        print(f"📁 Found {len(train_dataset)} training images")
        print(f"📁 Found {len(val_dataset)} validation images")
        print(f"🏷️  Number of classes: {self.num_classes}")
        print(f"🏷️  Classes: {self.class_names}")
        
        # Calculate class weights for balanced training
        if self.args.use_class_weights:
            class_counts = np.bincount(train_dataset.targets)
            class_weights = 1.0 / class_counts
            sample_weights = class_weights[train_dataset.targets]
            sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
            shuffle = False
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
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True
        )
        
        return train_dataset, val_dataset
    
    def create_model(self):
        """Create and configure the model"""
        if self.args.model_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(weights='IMAGENET1K_V2')
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, self.num_classes)
        elif self.args.model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(weights='IMAGENET1K_V1')
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        elif self.args.model_name == 'resnet50':
            model = models.resnet50(weights='IMAGENET1K_V2')
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        elif self.args.model_name == 'convnext_tiny':
            model = models.convnext_tiny(weights='IMAGENET1K_V1')
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, self.num_classes)
        else:
            raise ValueError(f"Unsupported model: {self.args.model_name}")
        
        # Add dropout for regularization
        if hasattr(model, 'classifier') and len(model.classifier) > 1:
            if not any(isinstance(layer, nn.Dropout) for layer in model.classifier):
                # Insert dropout before the final layer
                layers = list(model.classifier.children())
                layers.insert(-1, nn.Dropout(self.args.dropout_rate))
                model.classifier = nn.Sequential(*layers)
        
        model = model.to(self.device)
        return model
    
    def create_optimizer_and_scheduler(self, model):
        """Create optimizer and learning rate scheduler"""
        
        # Different learning rates for different parts
        if self.args.differential_lr:
            backbone_params = []
            classifier_params = []
            
            for name, param in model.named_parameters():
                if 'classifier' in name or 'fc' in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
            
            optimizer = torch.optim.AdamW([
                {'params': backbone_params, 'lr': self.args.learning_rate * 0.1},
                {'params': classifier_params, 'lr': self.args.learning_rate}
            ], weight_decay=self.args.weight_decay)
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay
            )
        
        # Learning rate scheduler
        if self.args.scheduler == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=self.args.epochs)
        elif self.args.scheduler == 'plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
        else:
            scheduler = None
        
        return optimizer, scheduler
    
    def train_epoch(self, model, optimizer, criterion):
        """Train for one epoch"""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Training")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            optimizer.zero_grad()
            
            if self.scaler:  # Mixed precision training
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, model, criterion):
        """Validate for one epoch"""
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Validation")
            
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                if self.args.test_time_augmentation:
                    # Test-time augmentation
                    outputs_list = []
                    for tta_transform in self.tta_transforms:
                        tta_inputs = torch.stack([tta_transform(transforms.ToPILImage()(img)) for img in inputs])
                        tta_inputs = tta_inputs.to(self.device)
                        outputs_list.append(model(tta_inputs))
                    outputs = torch.mean(torch.stack(outputs_list), dim=0)
                else:
                    outputs = model(inputs)
                
                loss = criterion(outputs, targets)
                running_loss += loss.item()
                
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                
                pbar.set_postfix({
                    'Loss': f'{running_loss/(batch_idx+1):.4f}',
                    'Acc': f'{100.*correct/total:.2f}%'
                })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc, all_predictions, all_targets
    
    def save_checkpoint(self, model, optimizer, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_accuracy': self.best_accuracy,
            'class_names': self.class_names,
            'args': vars(self.args)
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.args.output_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.args.output_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            
            # Also save just the model state dict for inference
            torch.save(model.state_dict(), os.path.join(self.args.output_dir, 'final_model.pt'))
        
        # Save latest
        latest_path = os.path.join(self.args.output_dir, 'latest_model.pt')
        torch.save(checkpoint, latest_path)
    
    def plot_training_history(self):
        """Plot training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Training Loss', color='blue')
        ax1.plot(self.val_losses, label='Validation Loss', color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label='Training Accuracy', color='blue')
        ax2.plot(self.val_accuracies, label='Validation Accuracy', color='red')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_classification_report(self, predictions, targets):
        """Generate detailed classification report"""
        report = classification_report(
            targets, predictions,
            target_names=self.class_names,
            output_dict=True
        )
        
        # Save report as JSON
        with open(os.path.join(self.args.output_dir, 'classification_report.json'), 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        print("\\n📊 Classification Report:")
        print(classification_report(targets, predictions, target_names=self.class_names))
        
        # Create confusion matrix
        cm = confusion_matrix(targets, predictions)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.show()
    
    def train(self):
        """Main training loop"""
        # Create output directory
        os.makedirs(self.args.output_dir, exist_ok=True)
        
        # Save training configuration
        config_path = os.path.join(self.args.output_dir, 'training_config.json')
        with open(config_path, 'w') as f:
            json.dump(vars(self.args), f, indent=2)
        
        # Prepare data
        train_dataset, val_dataset = self.create_datasets_and_loaders()
        
        # Create model
        model = self.create_model()
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_and_scheduler(model)
        
        # Loss function with label smoothing
        if self.args.label_smoothing > 0:
            criterion = nn.CrossEntropyLoss(label_smoothing=self.args.label_smoothing)
        else:
            criterion = nn.CrossEntropyLoss()
        
        print(f"\\n🚀 Starting training for {self.args.epochs} epochs...")
        start_time = time.time()
        
        for epoch in range(1, self.args.epochs + 1):
            print(f"\\n📅 Epoch {epoch}/{self.args.epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(model, optimizer, criterion)
            
            # Validate
            val_loss, val_acc, val_predictions, val_targets = self.validate_epoch(model, criterion)
            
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
            
            # Check for best model
            is_best = val_acc > self.best_accuracy
            if is_best:
                self.best_accuracy = val_acc
                self.patience_counter = 0
                print(f"🎉 New best validation accuracy: {val_acc:.2f}%")
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            if epoch % self.args.save_every == 0 or is_best:
                self.save_checkpoint(model, optimizer, epoch, is_best)
            
            # Print epoch summary
            print(f"📊 Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"📊 Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"🏆 Best Val Acc: {self.best_accuracy:.2f}%")
            
            # Early stopping
            if self.args.early_stopping > 0 and self.patience_counter >= self.args.early_stopping:
                print(f"\\n⏰ Early stopping triggered after {epoch} epochs")
                break
        
        # Training completed
        total_time = time.time() - start_time
        print(f"\\n✅ Training completed in {total_time/3600:.2f} hours")
        print(f"🏆 Best validation accuracy: {self.best_accuracy:.2f}%")
        
        # Generate final reports
        self.plot_training_history()
        self.generate_classification_report(val_predictions, val_targets)
        
        # Save final model info
        model_info = {
            'model_name': self.args.model_name,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'best_accuracy': self.best_accuracy,
            'total_epochs': epoch,
            'training_time_hours': total_time / 3600
        }
        
        with open(os.path.join(self.args.output_dir, 'model_info.json'), 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"\\n📁 All outputs saved to: {self.args.output_dir}")
        return model

def main():
    parser = argparse.ArgumentParser(description='Enhanced Crop Disease Detection Training')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to dataset with train/val folders')
    parser.add_argument('--output_dir', type=str, default='enhanced_weights',
                       help='Directory to save outputs')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='mobilenet_v3_large',
                       choices=['mobilenet_v3_large', 'efficientnet_b0', 'resnet50', 'convnext_tiny'],
                       help='Model architecture')
    parser.add_argument('--dropout_rate', type=float, default=0.3,
                       help='Dropout rate for regularization')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for regularization')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                       help='Label smoothing factor')
    
    # Advanced options
    parser.add_argument('--differential_lr', action='store_true',
                       help='Use different learning rates for backbone and classifier')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'plateau', 'none'],
                       help='Learning rate scheduler')
    parser.add_argument('--use_class_weights', action='store_true',
                       help='Use weighted sampling for class imbalance')
    parser.add_argument('--test_time_augmentation', action='store_true',
                       help='Use test-time augmentation during validation')
    
    # Early stopping and checkpointing
    parser.add_argument('--early_stopping', type=int, default=15,
                       help='Early stopping patience (0 to disable)')
    parser.add_argument('--save_every', type=int, default=5,
                       help='Save checkpoint every N epochs')
    
    # System parameters
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create trainer and start training
    trainer = AdvancedTrainer(args)
    model = trainer.train()
    
    print("\\n🎉 Training complete! Your enhanced model is ready.")

if __name__ == '__main__':
    main()