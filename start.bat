@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python ne nayden v PATH. Ustanovi Python 3.10+ s galkoy "Add Python to PATH".
    pause
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [ERROR] ffmpeg ne nayden v PATH. Skachay FFmpeg i dobav papku bin v PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import numpy, PIL, cv2" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing dependencies (first run only^)...
    ".venv\Scripts\pip.exe" install --disable-pip-version-check --prefer-binary -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo [3/3] Starting VI Loading Screen Maker...
echo.
".venv\Scripts\python.exe" scripts\wizard.py
echo.
pause
