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
if not defined LAB_ENABLE_SPECIALISTS set "LAB_ENABLE_SPECIALISTS=1"
if not defined LAB_WETLAB_MODEL set "LAB_WETLAB_MODEL=wave4_v5"
if not defined LAB_PHYSICS_FORCE_MODEL set "LAB_PHYSICS_FORCE_MODEL=wave5_v5"
if not defined LAB_MICROSCOPE_MODEL set "LAB_MICROSCOPE_MODEL=wave5_v5"
if not defined LAB_OPTICS_MODEL set "LAB_OPTICS_MODEL=wave6_v5"
if not defined LAB_CHEM_MODEL set "LAB_CHEM_MODEL=wave7_v5"
if not defined LAB_BIO_MODEL set "LAB_BIO_MODEL=wave7_v5"
if not defined LAB_PENDULUM_REUSE_HAND_BOXES set "LAB_PENDULUM_REUSE_HAND_BOXES=1"
if not defined LAB_AUTO_RESUME_INTERRUPTED set "LAB_AUTO_RESUME_INTERRUPTED=1"
echo Specialists Master Switch: LAB_ENABLE_SPECIALISTS=%LAB_ENABLE_SPECIALISTS%
start "backend" /D "%~dp0backend" cmd /k ""%PY%" backend_api.py"

echo [2/2] Starting frontend (port 5000)...
rem 依赖已装好时跳过 install，避免卡在 npx pnpm 导致前端起不来
set "FRONTEND_CMD=npx next dev -p 5000 --turbo"
if not exist "%~dp0frontend\node_modules\.bin\next.cmd" set "FRONTEND_CMD=npx pnpm install && !FRONTEND_CMD!"
start "frontend" /D "%~dp0frontend" cmd /k "!FRONTEND_CMD!"

echo.
echo Waiting for services to initialize...
timeout /t 3 /nobreak >nul
start http://localhost:5000
echo When ready, open: http://localhost:5000
echo.
pause
