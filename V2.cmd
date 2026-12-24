@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please install the Python environment first. See README.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" py\run.py studio --open
if errorlevel 1 pause
