#!/usr/bin/env python3
"""
Quick Start Script for Advanced Training
Optimized settings for better confidence calibration and healthy vs diseased classification
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    print("🌾 Starting Advanced Crop Disease Detection Training")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists("advanced_training.py"):
        print("❌ Error: advanced_training.py not found!")
        print("   Please run this script from the crop_disease_detection directory")
        return
    
    # Training configurations
    configs = {
        "quick": {
            "description": "Quick training for immediate improvement (2-3 hours)",
            "epochs": 100,
            "model": "mobilenet_v3_large"
        },
        "balanced": {
            "description": "Balanced training for good results (4-6 hours)",
            "epochs": 150,
            "model": "efficientnet_b0"
        },
        "intensive": {
            "description": "Intensive training for best results (8-12 hours)",
            "epochs": 200,
            "model": "efficientnet_b0"
        },
        "maximum": {
            "description": "Maximum training for production (12+ hours)",
            "epochs": 300,
            "model": "efficientnet_b0"
        }
    }
    
    print("🎯 Available Training Configurations:")
    for key, config in configs.items():
        print(f"   {key}: {config['description']}")
        print(f"      └─ {config['epochs']} epochs, {config['model']}")
    
    print("\n📝 Choose training configuration:")
    print("   1. quick     - Fast improvement")
    print("   2. balanced  - Recommended for most users")
    print("   3. intensive - High accuracy training")
    print("   4. maximum   - Production-ready model")
    print("   5. custom    - Enter custom parameters")
    
    while True:
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == "1":
            config_name = "quick"
            break
        elif choice == "2":
            config_name = "balanced"
            break
        elif choice == "3":
            config_name = "intensive"
            break
        elif choice == "4":
            config_name = "maximum"
            break
        elif choice == "5":
            config_name = "custom"
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, 3, 4, or 5.")
    
    if config_name == "custom":
        print("\n🔧 Custom Configuration:")
        epochs = int(input("Enter number of epochs (default 150): ") or "150")
        model = input("Enter model name (mobilenet_v3_large/efficientnet_b0/resnet50, default efficientnet_b0): ") or "efficientnet_b0"
        batch_size = int(input("Enter batch size (default 32): ") or "32")
        learning_rate = float(input("Enter learning rate (default 0.001): ") or "0.001")
    else:
        config = configs[config_name]
        epochs = config["epochs"]
        model = config["model"]
        batch_size = 32
        learning_rate = 0.001
    
    # Create output directory name based on config
    output_dir = f"./training_results_{config_name}_{epochs}epochs"
    
    print(f"\n🚀 Starting {config_name} training...")
    print(f"   📊 Epochs: {epochs}")
    print(f"   🏗️  Model: {model}")
    print(f"   📁 Output: {output_dir}")
    print(f"   ⏱️  Estimated time: {configs.get(config_name, {}).get('description', 'Custom duration')}")
    
    # Confirm before starting
    confirm = input("\n▶️  Start training? (y/N): ").strip().lower()
    if confirm != 'y':
        print("❌ Training cancelled.")
        return
    
    # Build command
    cmd = [
        sys.executable, "advanced_training.py",
        "--epochs", str(epochs),
        "--model_name", model,
        "--batch_size", str(batch_size),
        "--learning_rate", str(learning_rate),
        "--output_dir", output_dir,
        "--use_class_weights",
        "--label_smoothing", "0.1",
        "--differential_lr",
        "--scheduler", "cosine",
        "--early_stopping", "50",
        "--save_every", "25"
    ]
    
    print(f"\n💻 Executing command:")
    print(f"   {' '.join(cmd)}")
    print("\n" + "=" * 60)
    
    try:
        # Run training
        subprocess.run(cmd, check=True)
        
        print("\n" + "=" * 60)
        print("🎉 Training completed successfully!")
        print(f"📁 Results saved to: {output_dir}")
        print("\n📊 Next steps:")
        print(f"   1. Check training plots: {output_dir}/comprehensive_training_analysis.png")
        print(f"   2. Test new model: python improved_inference.py --input image1.JPG --model {output_dir}/final_model.pt")
        print(f"   3. Compare with old model: python improved_inference.py --input image1.JPG --compare")
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with error: {e}")
        print("📝 Check the error messages above for details.")
    except KeyboardInterrupt:
        print(f"\n⏹️  Training interrupted by user.")
        print(f"📁 Partial results may be saved in: {output_dir}")

if __name__ == "__main__":
    main()