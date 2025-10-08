#!/usr/bin/env python3
"""
Simple test script to verify the model works without FastAPI server complexity
"""
import requests
from app import app, CLASS_NAMES
from fastapi.testclient import TestClient

# Create test client
client = TestClient(app)

def test_model_directly():
    """Test the model loading and prediction directly"""
    print("=== Direct Model Test ===")
    
    # Test the root endpoint
    response = client.get("/")
    print(f"Root endpoint: {response.json()}")
    
    # Test prediction with image1.JPG
    with open("image1.JPG", "rb") as f:
        files = {"file": ("image1.JPG", f, "image/jpeg")}
        response = client.post("/predict", files=files)
        
    print(f"Prediction result: {response.json()}")
    print(f"Status code: {response.status_code}")

if __name__ == "__main__":
    test_model_directly()