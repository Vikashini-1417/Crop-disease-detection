#!/usr/bin/env python3
"""
Fixed Web App Startup Script
"""
import subprocess
import sys
import os
from pathlib import Path

def main():
    # Change to the correct directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    print("🌿 Starting Improved Crop Disease Detection Web App")
    print("📍 Directory:", os.getcwd())
    print("📍 Server will be available at: http://localhost:8000")
    print("🔧 Features: Bias correction, top predictions, confidence analysis")
    print("⏳ Starting server...")
    
    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "app:app", 
            "--host", "127.0.0.1", 
            "--port", "8000"
        ], check=True)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting server: {e}")

if __name__ == "__main__":
    main()