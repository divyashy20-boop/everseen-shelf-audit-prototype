$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$port = 8765

$modelRoot = $env:SHELF_AUDIT_MODEL_ROOT
if (-not $modelRoot) {
    if (Test-Path (Join-Path $repoRoot 'runs\resolution-comparison\artifacts\detector_research.pth')) {
        $modelRoot = $repoRoot
    } else {
        $projectRoots = Join-Path $env:USERPROFILE '.codex\.chatgpt-projects'
        $found = @()
        if (Test-Path $projectRoots) {
            foreach ($folder in Get-ChildItem -LiteralPath $projectRoots -Directory -ErrorAction SilentlyContinue) {
                $candidate = Join-Path $folder.FullName 'ps1'
                if (Test-Path (Join-Path $candidate 'runs\resolution-comparison\artifacts\detector_research.pth')) {
                    $found += $candidate
                }
            }
        }
        if ($found.Count -ne 1) {
            throw 'Could not find one local model folder. Set SHELF_AUDIT_MODEL_ROOT to the folder containing runs\resolution-comparison\artifacts\detector_research.pth.'
        }
        $modelRoot = $found[0]
    }
}

$modelRoot = (Resolve-Path -LiteralPath $modelRoot).Path
$checkpoint = Join-Path $modelRoot 'runs\resolution-comparison\artifacts\detector_research.pth'
if (-not (Test-Path -LiteralPath $checkpoint)) { throw "RF-DETR weights not found under $modelRoot" }

$python = Join-Path $modelRoot '.venv-gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $command = Get-Command python -ErrorAction SilentlyContinue
    if (-not $command) { throw 'Python was not found. Use the project GPU virtual environment.' }
    $python = $command.Source
}

$listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if (-not $listener) {
    Write-Host 'Starting RF-DETR and DINOv2 dashboard. Model load can take a little while.'
    Start-Process -FilePath $python -ArgumentList @('-m','shelf_audit.live_dashboard','--port',"$port",'--model-root',"`"$modelRoot`"") -WorkingDirectory $repoRoot -NoNewWindow
    Start-Sleep -Seconds 2
}
Start-Process "http://127.0.0.1:$port"
Write-Host "Dashboard: http://127.0.0.1:$port"
Write-Host "Model folder: $modelRoot"
Write-Host 'Keep this PowerShell window open while the dashboard is running. Press Ctrl+C here to stop it.'
