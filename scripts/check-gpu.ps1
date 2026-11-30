param([string]$Python = '.\.venv-train\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
nvidia-smi
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed. Check the NVIDIA driver.' }
& $Python -m fallguard.hardware --require-cuda --out reports/hardware-train.json
if ($LASTEXITCODE -ne 0) { throw 'PyTorch CUDA check failed; training was not started.' }
