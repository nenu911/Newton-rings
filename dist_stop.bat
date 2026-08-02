@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo Stopping Newton Ring server...

taskkill /FI "WINDOWTITLE eq NewtonRing" /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":18080.*LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo Server stopped.
pause
