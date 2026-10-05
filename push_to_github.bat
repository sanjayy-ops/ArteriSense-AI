@echo off
setlocal enabledelayedexpansion

echo =======================================================
echo     ArteriSense AI - Production GitHub Sync
echo =======================================================
echo.

cd /d "%~dp0"

echo [1/2] Verifying Git Status...
git status

echo.
echo [2/2] Pushing main branch to remote origin...
git push origin main

if %errorlevel% equ 0 (
    echo.
    echo =======================================================
    echo  SUCCESS: ArteriSense AI deployed to GitHub!
    echo  URL: https://github.com/sanjayy-ops/ArteriSense-AI
    echo =======================================================
) else (
    echo.
    echo =======================================================
    echo  Push completed or requires authentication check.
    echo =======================================================
)

pause
