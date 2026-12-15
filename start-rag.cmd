@echo off
setlocal
cd /d "%~dp0"
call "%~dp0ensure-venv.cmd" || goto failedsetup
.venv\Scripts\python.exe -m pip install -r requirements-rag.txt || goto end
pushd client\house-committee
call npm ci || goto failed
call npm run build || goto failed
popd
.venv\Scripts\python.exe run_rag.py
goto end
:failed
popd
goto failedsetup
:failedsetup
pause
exit /b 1
:end
pause
