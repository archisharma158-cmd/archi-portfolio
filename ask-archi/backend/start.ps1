# Start Ask Archi backend on Windows PowerShell
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "Starting Ask Archi FastAPI server at http://127.0.0.1:8000 ..." -ForegroundColor Green
$ProjectRoot = Split-Path -Parent $Root
$env:PYTHONPATH = $ProjectRoot
Set-Location $ProjectRoot
& "$Root\.venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000 --reload
