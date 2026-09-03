# ---------------------------------------------------------------------------
# Full Trung Nam retrain for REPRODUCIBILITY (PowerShell / Windows).
#
# Why: the committed TN checkpoints (2026-06-12) were trained on an NWP/data
# vintage overwritten when the merged data was rebuilt (2026-06-13, then
# 2026-07-22). The frozen adapters therefore do NOT reproduce the paper gains
# on the current data. The original data is gone, so the fix is to retrain on
# the CURRENT data. Uses the REGULAR current NWP (leak-free-full is infeasible;
# see notes). Paper checkpoints are backed up under _paper_backup_20260819/.
#
# Run overnight from the repo root, in PowerShell:
#     powershell -ExecutionPolicy Bypass -File code\trungnam\retrain_all.ps1
# or from an open PowerShell prompt:
#     & .\code\trungnam\retrain_all.ps1
#
# If you hit "CUDA out of memory" at the very first step, reboot first (a stale
# GPU allocation from a previous session), then rerun.
# ---------------------------------------------------------------------------
$ErrorActionPreference = 'Continue'
# repo root = two levels up from this script (code\trungnam\ -> repo)
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $repo
New-Item -ItemType Directory -Force -Path logs | Out-Null
$env:PYTHONIOENCODING = 'utf-8'

$backbones = @('iTransformer','LSTM','DLinear','TSMixer','ChebyKAN','NHiTS')
$horizons  = @(24,48,72,168,336)

$start = Get-Date
foreach ($H in $horizons) {
  foreach ($BB in $backbones) {
    $log = "logs/retrain_${BB}_h${H}.log"
    Write-Host "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  train H=$H  $BB  -> $log"
    py code/trungnam/train.py --config "code/configs/sapra_h${H}.json" --backbone $BB --force-train-backbone --save-ybase *> $log
    if ($LASTEXITCODE -ne 0) {
      Write-Host "    !! FAILED (exit $LASTEXITCODE) - see $log"
    } else {
      Get-Content $log -Tail 1
    }
  }
}
$mins = [int]((Get-Date) - $start).TotalMinutes
Write-Host "=== ALL DONE in $mins min ==="
Write-Host "Next: py code/trungnam/analyze.py all ; py code/paper/make_paper_figs.py"
