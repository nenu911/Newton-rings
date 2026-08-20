@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo ============================================================
echo   Newton Ring AI Platform - Build Standalone Package
echo ============================================================
echo.

:: ── Step 1: Check Python ──
where python >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python not found! Please install Python 3.9+ from https://python.org
    echo         Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

:: Verify the detected Python is 3.9+ (venv may not exist yet, so use system python)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python 3.9+ is required, but an older version was found.
    echo         Please upgrade from https://python.org
    pause
    exit /b 1
)
echo       Python OK.

:: ── Step 2: Create venv if needed ──
if not exist ".venv\Scripts\python.exe" (
    echo [1/7] Creating virtual environment...
    python -m venv .venv
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/7] Virtual environment already exists.
)

:: ── Step 3: Ensure pip is installed ──
echo [2/7] Checking pip installation...
.venv\Scripts\python.exe -m pip --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo       Installing pip...
    .venv\Scripts\python.exe -m ensurepip --upgrade >nul 2>&1
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to install pip.
        pause
        exit /b 1
    )
)
echo       pip OK.

:: ── Step 4: Install dependencies + PyInstaller ──
echo [3/7] Installing dependencies and PyInstaller...
echo       (This may take 2-3 minutes on first run...)
.venv\Scripts\python.exe -m pip install -q -r requirements.txt pyinstaller
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)
echo       Done.

:: ── Step 5: Run PyInstaller ──
echo [4/7] Building executable with PyInstaller...
echo       (This may take 2-5 minutes, please wait...)
.venv\Scripts\python.exe -m PyInstaller newton_ring.spec --noconfirm --clean
if %ERRORLEVEL% neq 0 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)
echo       Done.

:: ── Step 6: Copy static files and data ──
echo [5/7] Copying static files (HTML, JS, CSS)...

set DIST=dist\NewtonRing

:: Copy frontend files
copy /Y index.html    "%DIST%\" >nul
copy /Y app.js        "%DIST%\" >nul
copy /Y styles.css    "%DIST%\" >nul
if exist sw.js copy /Y sw.js         "%DIST%\" >nul
if exist manifest.json copy /Y manifest.json "%DIST%\" >nul
if exist icon-192.svg copy /Y icon-192.svg "%DIST%\" >nul 2>&1
if exist icon-512.svg copy /Y icon-512.svg "%DIST%\" >nul 2>&1

echo [6/7] Copying ML models...

:: Copy models directory
if not exist "%DIST%\models" mkdir "%DIST%\models"
xcopy /E /Y /Q models\*.json "%DIST%\models\" >nul

:: Copy sample library
echo [7/7] Copying sample library...
if not exist "%DIST%\样本库" mkdir "%DIST%\样本库"
if exist "样本库\*.json" (
    xcopy /E /Y /Q "样本库" "%DIST%\样本库\" >nul
)
if not exist "%DIST%\样本库\images" mkdir "%DIST%\样本库\images"

:: Copy launcher scripts
copy /Y dist_launcher.bat "%DIST%\启动.bat" >nul
copy /Y dist_stop.bat "%DIST%\停止.bat" >nul

echo.
echo ============================================================
echo   BUILD COMPLETE!
echo ============================================================
echo.
echo   Output directory: %DIST%\
echo.
echo   To distribute:
echo     1. Zip the entire "dist\NewtonRing" folder
echo     2. Send the zip to others
echo     3. They unzip and double-click "启动.bat"
echo.
echo   No Python installation needed on their computer!
echo ============================================================
echo.
pause
