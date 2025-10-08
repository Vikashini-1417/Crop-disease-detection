# b4_plantvillage/app.py
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from io import BytesIO
from PIL import Image
import torch
from torchvision import models, transforms

app = FastAPI(title="Crop Disease Detection API", version="1.0.0")

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy"
]

model = models.mobilenet_v3_large()
model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load("final_model.pt", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main web interface"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "PlantVillage MobileNetV3 API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict disease with bias correction"""
    image = Image.open(BytesIO(await file.read())).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        raw_probs = torch.nn.functional.softmax(outputs[0], dim=0)
        
        # Apply bias correction to reduce healthy class over-prediction
        corrected_probs = apply_bias_correction(raw_probs)
        
        idx = torch.argmax(corrected_probs).item()
        confidence = corrected_probs[idx].item()
        
        # Get top 3 predictions for better insight
        top3_probs, top3_indices = torch.topk(corrected_probs, 3)
        top_predictions = [
            {
                "label": CLASS_NAMES[idx.item()].replace('___', ' - ').replace('_', ' '),
                "confidence": prob.item()
            }
            for prob, idx in zip(top3_probs, top3_indices)
        ]
    
    return {
        "label": CLASS_NAMES[idx].replace('___', ' - ').replace('_', ' '),
        "confidence": float(confidence),
        "top_predictions": top_predictions,
        "note": "Bias-corrected prediction"
    }

def apply_bias_correction(probabilities, healthy_penalty=0.5):
    """Apply bias correction to reduce over-prediction of healthy classes"""
    corrected_probs = probabilities.clone()
    
    # Indices of healthy classes (positions 3, 4, 6, 10, 14)
    healthy_indices = [i for i, name in enumerate(CLASS_NAMES) if 'healthy' in name.lower()]
    
    # Get max probability for adaptive correction
    max_prob = torch.max(probabilities).item()
    penalty_factor = healthy_penalty
    
    # Apply stronger correction for overconfident predictions
    if max_prob > 0.8:
        penalty_factor = min(healthy_penalty * 1.5, 0.8)
    
    # Reduce confidence for healthy classes
    for idx in healthy_indices:
        corrected_probs[idx] *= (1 - penalty_factor)
    
    # Re-normalize probabilities
    corrected_probs = torch.nn.functional.softmax(corrected_probs, dim=0)
    return corrected_probs
