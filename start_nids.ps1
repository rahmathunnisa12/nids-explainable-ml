$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

Write-Host "====================================" -ForegroundColor Cyan
Write-Host "   NIDS SECURITY INTELLIGENCE" -ForegroundColor Cyan
Write-Host "====================================" -ForegroundColor Cyan

$python = ".\.venv312\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python virtual environment not found."
}

if (-not (Test-Path ".\.nids_secret")) {
    throw "Secret key file not found."
}

$env:NIDS_SECRET_KEY = (
    Get-Content ".\.nids_secret" -Raw
).Trim()

$env:NIDS_HTTPS = "0"

Write-Host "Security configuration loaded." -ForegroundColor Green

Write-Host "Starting NIDS Dashboard..." -ForegroundColor Yellow

Write-Host "URL: http://127.0.0.1:8000" -ForegroundColor Cyan

& $python .\dashboard\server.py