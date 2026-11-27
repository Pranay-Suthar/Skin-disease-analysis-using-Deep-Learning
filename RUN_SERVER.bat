@echo off
REM Quick start script - Fixed to work with actual model location

cd /d "%~dp0"

echo.
echo ========================================
echo  SKIN APP - FLASK SERVER
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Start the Flask server
echo Starting Flask server...
echo.
echo Server will run at: http://127.0.0.1:5000
echo.
echo API Endpoints:
echo  - Image Analysis:  POST http://127.0.0.1:5000/api/predict/
echo  - Chatbot:         POST http://127.0.0.1:5000/api/chat/
echo.
echo To stop the server, press CTRL+C
echo.

cd backend
python app.py

pause