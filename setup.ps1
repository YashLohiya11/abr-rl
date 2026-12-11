# One-shot setup for the abr-rl project (Windows PowerShell).
# Run from inside the abr-rl folder:
#     powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Start-Transcript -Path (Join-Path $PSScriptRoot "setup_log.txt") -Force | Out-Null
trap {
    Write-Host "`nSETUP FAILED: $_" -ForegroundColor Red
    Stop-Transcript | Out-Null
    Read-Host "Press Enter to close"
    exit 1
}

function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

Step "1/6 Checking Python"
python --version
if ($LASTEXITCODE -ne 0) { throw "Python not found. Install Python 3.11 or newer from python.org and tick 'Add to PATH'." }

Step "2/6 Creating virtual environment (.venv)"
if (-not (Test-Path ".venv")) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip --quiet

Step "3/6 Installing PyTorch (CPU build, small download)"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed - check your internet connection." }

Step "4/6 Installing project packages"
& $py -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) { throw "Package install failed." }

Step "5/6 Running data checks and data overview"
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed - check the output above." }
& $py scripts\explore_data.py

Step "6/6 Git: first commit"
if (Get-Command git -ErrorAction SilentlyContinue) {
    if (-not (Test-Path ".git")) {
        git init --quiet
        git add .
        git commit --quiet -m "Phase 0: project setup and data split"
        if ($LASTEXITCODE -eq 0) { Write-Host "Git repository created with first commit." }
        else { Write-Host "Git commit failed (probably name/email not set) - set them with git config and run again." -ForegroundColor Yellow }
    } else { Write-Host "Git repository already exists - skipped." }
} else {
    Write-Host "Git not installed - skipped. Install from git-scm.com later." -ForegroundColor Yellow
}

Write-Host "`nSETUP COMPLETE. Activate the environment next time with:  .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
Stop-Transcript | Out-Null
Read-Host "Press Enter to close"
