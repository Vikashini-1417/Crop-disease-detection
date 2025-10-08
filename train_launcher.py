#!/usr/bin/env python3
"""
Quick Training Launcher for Crop Disease Detection
Provides easy access to different training configurations
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

def check_dataset_structure(data_path):
    """Check if dataset has proper structure"""
    train_path = os.path.join(data_path, 'train')
    val_path = os.path.join(data_path, 'val')
    
    if not os.path.exists(train_path):
        print(f"❌ Training folder not found: {train_path}")
        return False
    
    if not os.path.exists(val_path):
        print(f"❌ Validation folder not found: {val_path}")
        return False
    
    # Count classes and images
    train_classes = len([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])
    val_classes = len([d for d in os.listdir(val_path) if os.path.isdir(os.path.join(val_path, d))])
    
    if train_classes == 0:
        print(f"❌ No class folders found in {train_path}")
        return False
    
    if val_classes == 0:
        print(f"❌ No class folders found in {val_path}")
        return False
    
    if train_classes != val_classes:
        print(f"⚠️  Warning: Different number of classes in train ({train_classes}) and val ({val_classes})")
    
    print(f"✅ Dataset structure looks good:")
    print(f"   📁 Training classes: {train_classes}")
    print(f"   📁 Validation classes: {val_classes}")
    
    return True

def install_requirements():
    """Install required packages for training"""
    print("📦 Installing training requirements...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
        print("✅ Requirements installed successfully")
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements")
        return False
    return True

def get_training_presets():
    """Get predefined training configurations"""
    return {
        'quick': {
            'description': 'Quick training for testing (10 epochs)',
            'args': '--epochs 10 --batch_size 64 --learning_rate 5e-4 --early_stopping 5'
        },
        'basic': {
            'description': 'Basic high-accuracy training (50 epochs)',
            'args': '--epochs 50 --batch_size 32 --learning_rate 3e-4 --weight_decay 1e-4 --label_smoothing 0.1 --differential_lr --scheduler cosine --use_class_weights --early_stopping 15 --dropout_rate 0.3'
        },
        'high_performance': {
            'description': 'High-performance training with EfficientNet (75 epochs)',
            'args': '--model_name efficientnet_b0 --epochs 75 --batch_size 24 --learning_rate 2e-4 --weight_decay 5e-5 --label_smoothing 0.15 --differential_lr --scheduler plateau --use_class_weights --test_time_augmentation --early_stopping 20 --dropout_rate 0.4'
        },
        'maximum': {
            'description': 'Maximum accuracy training with ConvNeXt (100 epochs)',
            'args': '--model_name convnext_tiny --epochs 100 --batch_size 16 --learning_rate 1e-4 --weight_decay 1e-3 --label_smoothing 0.2 --differential_lr --scheduler cosine --use_class_weights --test_time_augmentation --early_stopping 25 --dropout_rate 0.5'
        }
    }

def main():
    parser = argparse.ArgumentParser(description='Training Launcher for Crop Disease Detection')
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--preset', type=str, choices=['quick', 'basic', 'high_performance', 'maximum'], 
                       default='basic', help='Training preset configuration')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (auto-generated if not specified)')
    parser.add_argument('--install_deps', action='store_true', help='Install requirements before training')
    parser.add_argument('--enhanced', action='store_true', help='Use enhanced training script')
    
    args = parser.parse_args()
    
    print("🌿 Crop Disease Detection - Training Launcher")
    print("=" * 60)
    
    # Install dependencies if requested
    if args.install_deps:
        if not install_requirements():
            return
    
    # Check dataset structure
    if not check_dataset_structure(args.data_path):
        print("\\n❌ Please fix dataset structure and try again")
        print("Expected structure:")
        print("dataset/")
        print("├── train/")
        print("│   ├── class1/")
        print("│   ├── class2/")
        print("│   └── ...")
        print("└── val/")
        print("    ├── class1/")
        print("    ├── class2/")
        print("    └── ...")
        return
    
    # Get training configuration
    presets = get_training_presets()
    preset_config = presets[args.preset]
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = f"training_output_{args.preset}"
    
    # Choose training script
    script_name = "enhanced_training.py" if args.enhanced else "trained.py"
    
    print(f"\\n🚀 Starting training with preset: {args.preset}")
    print(f"📄 Description: {preset_config['description']}")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"🔧 Using script: {script_name}")
    
    # Build command
    if args.enhanced:
        cmd = [
            sys.executable, "enhanced_training.py",
            "--data_path", args.data_path,
            "--output_dir", args.output_dir
        ] + preset_config['args'].split()
    else:
        # Use original training script with basic args
        cmd = [
            sys.executable, "trained.py",
            "--data_path", args.data_path,
            "--output_dir", args.output_dir,
            "--epochs", "25",
            "--batch_size", "32"
        ]
    
    print(f"\\n📝 Command: {' '.join(cmd)}")
    print("\\n" + "="*60)
    
    try:
        # Run training
        subprocess.run(cmd, check=True)
        print("\\n🎉 Training completed successfully!")
        print(f"📁 Check results in: {args.output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"\\n❌ Training failed with error code: {e.returncode}")
    except KeyboardInterrupt:
        print("\\n⏸️  Training interrupted by user")

if __name__ == '__main__':
    main()