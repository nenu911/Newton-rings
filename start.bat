@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo ============================================
echo   Newton Ring AI Platform - Start
echo ============================================
echo.

:: Kill any lingering processes
taskkill /FI "WINDOWTITLE eq NewtonRing" /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":18080.*LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

:: Check if .venv exists
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found! Run: python -m venv .venv
    echo        Then: .venv\Scripts\pip install fastapi uvicorn pillow numpy opencv-python
    pause
    exit /b 1
)

:: Install deps if requirements.txt exists
if exist "requirements.txt" (
    .venv\Scripts\python.exe -m pip install -r requirements.txt >nul 2>&1
)

echo [OK] Starting server on http://localhost:18080 ...
timeout /t 1 >nul

start "NewtonRing" cmd /k ".venv\Scripts\python.exe server.py --port 18080 --host 127.0.0.1"

echo.
echo Waiting for server to be ready...
ping -n 5 127.0.0.1 >nul

echo [OK] Browser opening...
timeout /t 1 >nul
start http://localhost:18080/

echo.
echo ============================================
echo   Server: http://localhost:18080/
echo   API docs: http://localhost:18080/docs
echo ============================================
echo.
