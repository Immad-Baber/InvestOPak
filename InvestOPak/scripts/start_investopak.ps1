# Starts InvestOPak: the main backend + website (port 8000) and Module 2 news sentiment (port 8002).
#
#   start_investopak.bat                  -> double-click: both servers
#   .\start_investopak.ps1 -NoModule2     -> backend only (faster, uses less memory; no FinBERT news box)
#   .\start_investopak.ps1 -RefreshNews   -> also fetch today's news first (about 2 minutes)
#
# Speed notes:
#  * The backend binds to 0.0.0.0 exactly like the README command.
#  * Everything uses 127.0.0.1, never "localhost": on Windows "localhost" is tried as IPv6 (::1)
#    first, and a refused IPv6 connection costs about 2 seconds per request.
param([switch]$RefreshNews, [switch]$NoModule2)

$root    = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$module2 = Join-Path $root "module 2 news sentiment analysis"
$app     = Join-Path $root "InvestOPak"
if (-not (Test-Path $app)) { Write-Host "Folder not found: $app" -ForegroundColor Red; Read-Host "Press Enter to exit"; exit 1 }

if (-not $NoModule2) {
    if (-not (Test-Path $module2)) { Write-Host "Folder not found: $module2" -ForegroundColor Red; Read-Host "Press Enter to exit"; exit 1 }
    if ($RefreshNews) {
        Write-Host "Fetching today's PSX news and scoring it with FinBERT..." -ForegroundColor Cyan
        Push-Location $module2; py -m ingestion.fetch_daily_news; Pop-Location
    }
    Write-Host "Starting Module 2 (FinBERT news sentiment) on port 8002..." -ForegroundColor Cyan
    Start-Process powershell -ArgumentList "-NoExit", "-Command",
        "`$host.UI.RawUI.WindowTitle='InvestOPak - Module 2 (port 8002)'; Set-Location -LiteralPath '$module2'; py -m uvicorn api.app:app --host 127.0.0.1 --port 8002"
}

Write-Host "Starting main backend + website on port 8000..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle='InvestOPak - Backend (port 8000)'; Set-Location -LiteralPath '$app'; py -m uvicorn backend.main:app --host 0.0.0.0 --port 8000"

$ready = [ordered]@{ "Backend" = "http://127.0.0.1:8000/api/system/health" }
if (-not $NoModule2) { $ready["Module 2"] = "http://127.0.0.1:8002/api/module2/health" }
foreach ($name in $ready.Keys) {
    $ok = $false
    for ($i = 0; $i -lt 90 -and -not $ok; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 $ready[$name] | Out-Null; $ok = $true } catch { Start-Sleep -Seconds 1 }
    }
    if ($ok) { Write-Host "$name is up." -ForegroundColor Green }
    else     { Write-Host "$name did not start within 90 s - check its window for the error." -ForegroundColor Yellow }
}
Start-Process "http://127.0.0.1:8000/forecasting-lab.html"
