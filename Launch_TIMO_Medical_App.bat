@echo off
cd /d "%~dp0"
echo ============================================================================
echo   TIMO-v2.5 Portable Clinical Decision Support App (SQLite + Auto GPU/CPU)
echo   Starting local medical interface at http://127.0.0.1:8780/
echo ============================================================================
if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" "ui\server.py" --port 8780
) else (
    python "ui\server.py" --port 8780
)
pause
