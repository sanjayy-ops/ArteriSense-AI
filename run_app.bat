@echo off
title ArteriSense AI Launcher
echo ========================================================
echo   ArteriSense AI: Clinical Coronary Decision Twin
echo   Actionable Cardiovascular Recourse & Decision Support
echo ========================================================
echo.
echo Starting Streamlit Local Server...
echo Navigate to http://localhost:8501 in your browser.
echo.
python -m streamlit run app/main.py
pause
