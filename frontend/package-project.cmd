@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\package-project.ps1"
if errorlevel 1 (
  echo.
  echo Packaging failed.
)
pause
endlocal
