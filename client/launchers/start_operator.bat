@echo off
rem Opens the FADA operator window (Windows). The station API starts by itself and stops when the window closes.
rem The address of the central server goes in the file .env of the repository folder:   FADA_CENTRAL_URL=http://192.168.1.10:8000
cd /d "%~dp0\..\.."
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
"%PY%" client\run_window.py --start-api > "%USERPROFILE%\FADA_operator.log" 2>&1
