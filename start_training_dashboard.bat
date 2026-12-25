@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" training_dashboard.py
) else (
  py -3 training_dashboard.py
)
pause
