#!/usr/bin/env python3
"""
Web app startup script for Crop Disease Detection
"""
import subprocess
import sys
import webbrowser
import time
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("🔧 Installing/updating requirements...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

def start_server():
    """Start the FastAPI server"""
    print("🚀 Starting Crop Disease Detection Web App...")
    print("📍 Server will be available at: http://localhost:8000")
    print("⏳ Starting server (this may take a few seconds)...")
    
    # Start uvicorn server
    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "app:app", 
            "--host", "127.0.0.1", 
            "--port", "8000",
            "--reload"
        ], check=True)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting server: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure you're in the crop_disease_detection directory")
        print("2. Make sure your virtual environment is activated")
        print("3. Try running: pip install -r requirements.txt")

def main():
    """Main startup function"""
    print("🌿 Crop Disease Detection Web App")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("app.py").exists():
        print("❌ Error: app.py not found!")
        print("Make sure you're in the crop_disease_detection directory")
        return
    
    if not Path("final_model.pt").exists():
        print("❌ Error: final_model.pt not found!")
        print("Make sure the model file is in the current directory")
        return
    
    try:
        # Install requirements
        install_requirements()
        
        # Start server
        start_server()
        
    except Exception as e:
        print(f"❌ Startup error: {e}")

if __name__ == "__main__":
    main()