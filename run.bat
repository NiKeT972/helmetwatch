@echo off
REM HelmetWatch one-command start for Windows.
REM First run: creates .venv and installs pinned packages (5-10 minutes). Later runs start in seconds.
setlocal
cd /d "%~dp0"
title HelmetWatch

REM Prefer Python 3.12, then 3.11, via the Windows "py" launcher; fall back to "python".
set "PY="
py -3.12 -c "" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3.11 -c "" >nul 2>&1 && set "PY=py -3.11"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python 3.11 or 3.12 was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment with %PY% ...
  %PY% -m venv .venv || goto failed
)

REM Reinstall only when requirements.txt changed since the last successful install.
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>&1
if errorlevel 1 (
  echo Installing packages - first run takes 5-10 minutes ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip || goto failed
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
  copy /y requirements.txt .venv\installed-requirements.txt >nul
)

echo Starting HelmetWatch on http://127.0.0.1:7860  (close this window to stop)
".venv\Scripts\python.exe" app.py
pause
exit /b 0

:failed
echo.
echo Setup failed. Check your internet connection, delete the .venv folder and run run.bat again.
pause
exit /b 1
