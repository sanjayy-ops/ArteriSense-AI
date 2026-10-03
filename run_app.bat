@echo off
title AngioTwin AI Launcher
echo ========================================================
echo   AngioTwin AI: Clinical Coronary Decision Twin
echo   Actionable Cardiovascular Recourse & Decision Support
echo ========================================================
echo.
echo Starting Streamlit Local Server...
echo Navigate to http://localhost:8501 in your browser.
echo.
python -m streamlit run app/main.py
pause
