@echo off
REM Setup and run the Skin App Flask backend
REM This batch file will:
REM 1. Check environment setup
REM 2. Download the ML model (if missing)
REM 3. Start the Flask server

cd /d "%~dp0"

echo.
echo ========================================
echo  SKIN APP - SETUP AND RUN
echo ========================================
echo.

REM Check Python installation
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python and add it to your PATH
    pause
    exit /b 1
)

echo [1/3] Checking setup...
python check_setup.py

if %errorlevel% neq 0 (
    echo.
    echo [2/3] Downloading ML model (this may take a few minutes)...
    python download_model.py
    
    if %errorlevel% neq 0 (
        echo.
        echo WARNING: Model download failed
        echo The app will use DEMO MODE for testing
        echo.
    ) else (
        echo Model downloaded successfully!
    )
)

echo.
echo [3/3] Starting Flask server...
echo.
echo ========================================
echo Server running at: http://127.0.0.1:5000
echo Chatbot API: http://127.0.0.1:5000/api/chat/
echo ========================================
echo.

python app.py

pause
