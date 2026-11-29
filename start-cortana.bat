@echo off
REM Launch Cortana. Requires Ollama running (it usually auto-starts on Windows).
title Cortana
echo Starting Cortana on http://localhost:8600 ...
echo (first load takes ~30s to warm the voice/ears; leave this window open)
start "" http://localhost:8600
"E:\cortana\.venv\Scripts\python.exe" -m uvicorn server:app --port 8600 --app-dir "E:\cortana\app"
