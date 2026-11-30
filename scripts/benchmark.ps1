param([string]$DatasetDir = 'data/ntu', [string]$CheckpointDir = 'checkpoints', [switch]$Prepare)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
& "$PSScriptRoot/check-gpu.ps1"
if ($Prepare) {
    & .\.venv-train\Scripts\python.exe -m fallguard.prepare --dataset-dir $DatasetDir
    if ($LASTEXITCODE -ne 0) { throw 'NTU preparation failed; training was not started.' }
}
& .\.venv-train\Scripts\python.exe -m fallguard.train --data (Join-Path $DatasetDir 'windows') --checkpoint-dir $CheckpointDir --benchmark --export
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed. Inspect the error before a main run.' }
