@echo off
chcp 65001 >/dev/null
cd /d "%~dp0"

echo ==========================================
echo   Lab Scoring System Demo
echo ==========================================
echo.
echo [1/2] Starting backend (port 5001)...
start "backend" cmd /c "cd backend ^&^& python backend_api.py"

echo [2/2] Starting frontend (port 5000)...
start "frontend" cmd /c "cd frontend ^&^& npx pnpm install ^&^& npx next dev -p 5000 --turbo"

echo.
echo Waiting for services to initialize...
timeout /t 3 /nobreak >nul
start http://localhost:5000
echo When ready, open: http://localhost:5000
echo.
pause
