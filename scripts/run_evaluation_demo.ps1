param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $repoRoot ".venv313\Scripts\python.exe"
$requiredReports = @(
    "alzheimer_mri_images_metrics.json",
    "alzheimer_nemar_eeg_metrics.json",
    "alzheimer_darwin_metrics.json",
    "parkinsons_uci_replicated_metrics.json",
    "parkinsons_physionet_gait_metrics.json"
)

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project Python was not found at '$python'. From '$repoRoot', create it with: py -3.13 -m venv .venv313; then install requirements.txt."
}

$missingReports = @($requiredReports | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path $repoRoot "reports\$_") -PathType Leaf)
})
if ($missingReports.Count -gt 0) {
    throw "Saved dashboard reports are missing: $($missingReports -join ', '). Restore or generate them before the evaluation."
}

Push-Location $repoRoot
try {
    & $python -c "import streamlit, pandas"
    if ($LASTEXITCODE -ne 0) {
        throw "Streamlit or pandas is missing. Install project dependencies with: .\.venv313\Scripts\python.exe -m pip install -r requirements.txt"
    }

    Write-Host "Starting NeuroSenseAI research dashboard from $repoRoot"
    Write-Host "Open the local address printed below. Press Ctrl+C here to stop the demo."
    $streamlitArgs = @("-m", "streamlit", "run", (Join-Path $repoRoot "app.py"))
    if ($NoBrowser) {
        $streamlitArgs += "--server.headless=true"
    }
    & $python @streamlitArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Streamlit exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
