# 🌿 Crop Disease Detection Web Application

A complete web application for detecting plant diseases using deep learning. Upload plant leaf images and get instant AI-powered disease classification with confidence scores.

## 🚀 Quick Start

### Option 1: One-Click Start (Windows)
```bash
# Double-click this file to start the web app
start_webapp.bat
```

### Option 2: Python Script
```bash
cd D:\final\crop_disease_detection
python run_webapp.py
```

### Option 3: Manual Setup
```bash
cd D:\final\crop_disease_detection
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

## 🌐 Access the Web App

Once started, open your browser and go to:
**http://localhost:8000**

## ✨ Features

### Web Interface
- 🎨 **Modern UI** - Clean, responsive design that works on desktop and mobile
- 📁 **Drag & Drop** - Simply drag plant images onto the interface
- 📷 **Image Preview** - See your uploaded image before analysis
- 🔄 **Real-time Processing** - Get results in seconds
- 📊 **Confidence Scores** - Visual confidence bars and percentages
- 🎯 **Disease Classification** - Identifies 15+ plant diseases

### Supported Plants & Diseases
- **Apple**: Apple scab, Black rot, Cedar apple rust, Healthy
- **Blueberry**: Healthy
- **Cherry**: Powdery mildew, Healthy  
- **Corn (Maize)**: Cercospora leaf spot, Common rust, Northern Leaf Blight, Healthy
- **Grape**: Black rot, Esca (Black Measles), Leaf blight, Healthy

### API Endpoints
- `GET /` - Web interface
- `POST /predict` - Upload image for disease prediction
- `GET /health` - Health check endpoint

## 📱 How to Use

1. **Start the Application**
   ```bash
   python run_webapp.py
   ```

2. **Open Web Browser**
   - Navigate to http://localhost:8000

3. **Upload Plant Image**
   - Click "Choose Image File" or drag & drop
   - Supports JPG, PNG, and other image formats

4. **Get Results**
   - Click "Analyze Plant Disease"
   - View prediction results with confidence scores

## 🛠️ Technical Details

### Model Information
- **Architecture**: MobileNetV3_Large
- **Input Size**: 224×224 pixels
- **Training Dataset**: PlantVillage 
- **Model File**: `final_model.pt` (17MB)
- **Inference Time**: ~1-2 seconds per image

### Technology Stack
- **Backend**: FastAPI (Python)
- **Frontend**: HTML5, CSS3, JavaScript
- **ML Framework**: PyTorch, TorchVision
- **Web Server**: Uvicorn

## 📁 Project Structure

```
crop_disease_detection/
├── app.py                 # FastAPI web application
├── inference.py           # CLI prediction script  
├── static/               
│   └── style.css         # Web interface styling
├── templates/
│   └── index.html        # Web interface HTML
├── final_model.pt        # Trained model weights
├── requirements.txt      # Python dependencies
├── run_webapp.py         # Web app startup script
├── start_webapp.bat      # Windows batch starter
├── test_api.py           # API testing script
├── image1.JPG            # Sample test image
├── image2.JPG            # Sample test image
└── README.md             # This file
```

## 🧪 Testing

### CLI Testing
```bash
python inference.py --input image1.JPG
python inference.py --input image2.JPG
```

### API Testing
```bash
python test_api.py
```

### Web Testing
1. Start the web app: `python run_webapp.py`
2. Open http://localhost:8000
3. Upload `image1.JPG` or `image2.JPG`
4. Check prediction results

## 🔧 Troubleshooting

### Server Won't Start
```bash
# Make sure you're in the correct directory
cd D:\final\crop_disease_detection

# Check if all files exist
ls app.py final_model.pt requirements.txt

# Reinstall dependencies
pip install -r requirements.txt
```

### Model Loading Errors
```bash
# Verify model file exists and is not corrupted
ls -la final_model.pt

# Should show ~17MB file size
```

### Import Errors
```bash
# Activate virtual environment first
.venv\Scripts\Activate.ps1

# Then install requirements
pip install -r requirements.txt
```

## 🌟 Example Results

### Sample Prediction
```json
{
  "label": "Apple___healthy", 
  "confidence": 0.97
}
```

### Confidence Interpretation
- **90-100%**: Very confident prediction
- **70-89%**: Confident prediction  
- **50-69%**: Moderate confidence
- **Below 50%**: Low confidence (may need better image)

## 📊 Performance

- **Accuracy**: High accuracy on PlantVillage test set
- **Speed**: 1-2 seconds per prediction
- **Memory**: ~500MB RAM usage
- **CPU**: Works on standard consumer hardware
- **GPU**: Optional (CPU inference is fast enough)

## 🔄 Development

### Adding New Features
1. Modify `app.py` for backend changes
2. Update `templates/index.html` for UI changes  
3. Edit `static/style.css` for styling changes
4. Test with `python test_api.py`

### Model Updates
1. Replace `final_model.pt` with new model
2. Update `CLASS_NAMES` in `app.py` if classes change
3. Test predictions with sample images

## 📄 License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

## 🤝 Contributing

See `contributor.md` for contribution guidelines.

---

**🎉 Your crop disease detection web app is ready to use!**

Open http://localhost:8000 in your browser and start detecting plant diseases! 🌱