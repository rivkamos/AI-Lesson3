@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
  if not errorlevel 1 exit /b 0
  echo Existing .venv is broken. Rename it and start again.
  exit /b 1
)
for %%V in (3.12 3.11) do (
  py -%%V -c "import venv" >nul 2>&1
  if not errorlevel 1 (
    py -%%V -m venv .venv
    goto check
  )
)
for %%P in (python python3 py) do (
  %%P -c "import sys, venv; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
  if not errorlevel 1 (
    %%P -m venv .venv
    goto check
  )
)
echo Python 3.11 or newer was not found. Install Python 3.12 from https://www.python.org/downloads/windows/
echo Enable Add Python to PATH, reopen PowerShell, and run this launcher again.
exit /b 1
:check
if errorlevel 1 goto failed
if not exist ".venv\Scripts\python.exe" goto failed
exit /b 0
:failed
echo Could not create .venv. Check the Python errors above.
exit /b 1
