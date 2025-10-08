@echo off
echo 🌿 Crop Disease Detection Web App
echo ====================================
echo.
echo 🔧 Setting up virtual environment...

REM Create and activate virtual environment if it doesn't exist
if not exist ".venv\" (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo 📦 Installing dependencies...
pip install -r requirements.txt

echo.
echo 🚀 Starting web application...
echo 📍 Open your browser to: http://localhost:8000
echo.
echo ⏳ Starting server... (Press Ctrl+C to stop)
echo.

python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload

echo.
echo 🛑 Server stopped.
pause