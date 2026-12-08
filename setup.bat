@echo off
REM Fashion AI Project - Windows Setup Script
REM Run this from the project root directory

echo ============================================
echo   Fashion AI Project - Setup
echo ============================================

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

REM Create virtual environment
echo.
echo [1/4] Creating virtual environment...
if not exist "venv" (
    python -m venv venv
    echo   Created venv\
) else (
    echo   venv\ already exists
)

REM Activate and upgrade pip
echo.
echo [2/4] Upgrading pip...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

REM Install requirements
echo.
echo [3/4] Installing dependencies...
pip install -r requirements.txt

REM Create dataset directories
echo.
echo [4/4] Creating dataset directories...
if not exist "datasets\DeepFashion2\img_highres" mkdir datasets\DeepFashion2\img_highres
if not exist "datasets\DeepFashion2\annotations" mkdir datasets\DeepFashion2\annotations
if not exist "datasets\FashionIQ\images" mkdir datasets\FashionIQ\images
if not exist "datasets\FashionIQ\captions" mkdir datasets\FashionIQ\captions
if not exist "datasets\Polyvore\images" mkdir datasets\Polyvore\images
if not exist "datasets\Polyvore\metadata" mkdir datasets\Polyvore\metadata
echo   Dataset directories created

echo.
echo ============================================
echo   Setup Complete!
echo ============================================
echo.
echo To activate the environment:
echo   venv\Scripts\activate
echo.
echo Next steps:
echo   1. Download datasets (see datasets/DOWNLOAD_GUIDE.md)
echo   2. Run preprocessing: python scripts\preprocess_deepfashion2.py
echo.
pause
