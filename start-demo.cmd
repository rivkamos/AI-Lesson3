@echo off
setlocal
cd /d "%~dp0"
set "OPENAI_API_KEY="
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-demo.txt || goto end
if not exist client\house-committee\dist\house-committee\browser\index.html (
  pushd client\house-committee
  call npm ci && call npm run build
  popd
)
start "" /b powershell -NoProfile -Command "Start-Sleep 3; Start-Process http://127.0.0.1:8000"
.venv\Scripts\python.exe -m uvicorn main:app
:end
pause
