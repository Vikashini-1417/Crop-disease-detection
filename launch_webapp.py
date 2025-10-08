#!/usr/bin/env python3
"""
Simple Web App Launcher
Ensures all dependencies are loaded correctly
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

try:
    import torch
    print("✅ PyTorch imported successfully")
    
    from torchvision import models, transforms
    print("✅ TorchVision imported successfully")
    
    from fastapi import FastAPI, UploadFile, File, Request
    print("✅ FastAPI imported successfully")
    
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from fastapi.templating import Jinja2Templates
    print("✅ FastAPI components imported successfully")
    
    from PIL import Image
    print("✅ PIL imported successfully")
    
    # Import the app
    from app import app
    print("✅ App imported successfully")
    
    print("\n🌿 All imports successful! Starting web server...")
    
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, reload=False)
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Installing missing dependencies...")
    
    import subprocess
    import sys
    
    # Install missing packages
    packages = ['fastapi', 'uvicorn[standard]', 'python-multipart', 'jinja2']
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
        except:
            print(f"Failed to install {package}")
    
    print("Please try running the script again.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("Please check your app.py file for issues.")