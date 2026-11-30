param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$fallguardUrl = "http://127.0.0.1:$Port"
try {
    $fallguardStatus = Invoke-RestMethod -Uri "$fallguardUrl/api/status" -TimeoutSec 2
} catch {
    $fallguardStatus = $null
}
if ($fallguardStatus.alert_mode -eq 'repo_risk' -and $null -ne $fallguardStatus.providers_requested) {
    Write-Host "FallGuard is already running at $fallguardUrl"
    return
}

& .\.venv-app\Scripts\python.exe -m uvicorn fallguard.app:app --host 127.0.0.1 --port $Port
if ($LASTEXITCODE -ne 0) { throw "Could not start FallGuard at $fallguardUrl. Check the Uvicorn error above." }
