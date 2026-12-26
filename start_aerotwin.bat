@echo off
echo Starting AeroTwin SciML Backend (FastAPI + PyTorch) on http://127.0.0.1:8000 ...
start "AeroTwin API" cmd /k "cd /d %~dp0 && python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000"
timeout /t 2 /nobreak >nul
echo Starting AeroTwin 3D Digital Twin Dashboard on http://127.0.0.1:5173 ...
start "AeroTwin UI" cmd /k "cd /d %~dp0\frontend && npm run dev"
echo Both servers launched! Open http://127.0.0.1:5173 in your browser.
