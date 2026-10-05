@echo off
setlocal enabledelayedexpansion
title ArteriSense AI - Clinical Decision Support Platform

:: 1. Force working directory to this script's directory
cd /d "%~dp0"

echo ======================================================================
echo   🫀  ArteriSense AI: Clinical Decision Support Platform
echo   Actionable Cardiovascular Recourse ^& Coronary Vascular Perfusion Model
echo ======================================================================
echo.

:: 2. Locate the active Python executable with dependencies installed
set "PYTHON_EXE=python"
if exist "C:\Users\sanja\Miniconda3\python.exe" (
    set "PYTHON_EXE=C:\Users\sanja\Miniconda3\python.exe"
)

echo [1/3] Using Python: !PYTHON_EXE!
!PYTHON_EXE! -c "import streamlit, shap, sklearn; print('[2/3] All clinical libraries verified successfully.')"
if errorlevel 1 (
    echo [ERROR] Required libraries not found. Installing requirements...
    !PYTHON_EXE! -m pip install -r requirements.txt
)

echo [3/3] Launching ArteriSense AI on http://localhost:8501 ...
echo.

:: 3. Launch default browser after 2 seconds
start "" http://localhost:8501

:: 4. Start Streamlit
!PYTHON_EXE! -m streamlit run app/main.py --server.port 8501

if errorlevel 1 (
    echo.
    echo ======================================================================
    echo   [ERROR] Streamlit encountered an issue. See above for details.
    echo ======================================================================
    echo.
)

pause
