@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo   Lab Scoring System Demo
echo ==========================================
echo.

rem ---- 选择后端 Python：需能 import flask/mediapipe/ultralytics/onnxruntime ----
rem 优先级：环境变量 LAB_PYTHON > Anaconda/Miniconda > PATH 中的 python
set "PY="
set "CHECK=import flask, mediapipe, ultralytics, onnxruntime"
for %%P in ("%LAB_PYTHON%" "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe") do (
  if not defined PY if not "%%~P"=="" if exist "%%~P" (
    "%%~P" -c "!CHECK!" >nul 2>&1 && set "PY=%%~P"
  )
)
if not defined PY (
  for /f "delims=" %%P in ('where python 2^>nul') do (
    if not defined PY (
      "%%P" -c "!CHECK!" >nul 2>&1 && set "PY=%%P"
    )
  )
)
if not defined PY (
  echo [ERROR] 未找到已安装后端依赖的 Python。
  echo         请在要使用的 Python 中运行：
  echo         pip install flask flask-cors opencv-python mediapipe ultralytics numpy onnxruntime
  echo         或设置环境变量 LAB_PYTHON 指向该 python.exe
  echo.
  pause
  exit /b 1
)
echo Backend Python: %PY%
if /i "%~1"=="--check" exit /b 0

echo [1/2] Starting backend (port 5001)...
start "backend" /D "%~dp0backend" cmd /k ""%PY%" backend_api.py"

echo [2/2] Starting frontend (port 5000)...
start "frontend" /D "%~dp0frontend" cmd /k "npx pnpm install && npx next dev -p 5000 --turbo"

echo.
echo Waiting for services to initialize...
timeout /t 3 /nobreak >nul
start http://localhost:5000
echo When ready, open: http://localhost:5000
echo.
pause
