@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\open-system.ps1"
if errorlevel 1 (
  echo.
  echo Startup failed. See .local-server.log for details.
  pause
  exit /b 1
)
endlocal
