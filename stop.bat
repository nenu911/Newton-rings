@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"

:: Kill by window title
taskkill /FI "WINDOWTITLE eq NewtonRing" /F >nul 2>&1

:: Kill by port
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":18080.*LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo Services stopped.
timeout /t 1 >nul
