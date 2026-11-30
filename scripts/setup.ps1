param([string]$Python = 'py', [switch]$SkipTraining)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if ($Python -eq 'py') {
    & py -3.11 -m venv .venv-app
} else {
    & $Python -m venv .venv-app
}
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required. Supply -Python with its full path.' }
& .\.venv-app\Scripts\python.exe -c "import sys; assert sys.version_info[:2] == (3,11), 'Use Python 3.11'"
if ($LASTEXITCODE -ne 0) { throw 'Wrong Python version.' }
& .\.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
if ($LASTEXITCODE -ne 0) { throw 'App dependency installation failed.' }
if (-not $SkipTraining) {
    & .\.venv-app\Scripts\python.exe -m venv .venv-train
    if ($LASTEXITCODE -ne 0) { throw 'Training environment creation failed.' }
    & .\.venv-train\Scripts\python.exe -m pip install -r requirements-train.txt
    if ($LASTEXITCODE -ne 0) { throw 'Training dependencies failed.' }
    & .\.venv-train\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch CUDA install failed.' }
    & "$PSScriptRoot/check-gpu.ps1"
}
