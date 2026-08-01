@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo ============================================
echo   Newton Ring AI Platform
echo ============================================
echo.

:: Kill any lingering processes on port 18080
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":18080.*LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo [OK] Starting server on http://localhost:18080 ...
start "NewtonRing" /B NewtonRingServer.exe --port 18080 --host 127.0.0.1

echo Waiting for server to be ready...
timeout /t 3 >nul

echo [OK] Opening browser...
start http://localhost:18080/

echo.
echo ============================================
echo   Server: http://localhost:18080/
echo   Press any key to stop the server
echo ============================================
echo.
pause >nul

echo.
echo Stopping server...
taskkill /FI "WINDOWTITLE eq NewtonRing" /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":18080.*LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)
echo Server stopped.
