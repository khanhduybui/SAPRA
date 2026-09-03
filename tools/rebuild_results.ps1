# Rebuild every result artifact the paper depends on, under the solar-elevation
# night rule. Backbones are NOT retrained: their loss is a plain L1 that never
# touches the night mask, so the cached checkpoints stay valid. Only the 60 SAPRA
# adapters are retrained, which is what removes the train/eval mismatch.
#
#   powershell -ExecutionPolicy Bypass -File tools\rebuild_results.ps1
#
# Expect ~16 h on one GPU. Logs land in logs\rebuild\.

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
$logs = Join-Path $repo "logs\rebuild"
New-Item -ItemType Directory -Force $logs | Out-Null
$horizons = @(24, 48, 72, 168, 336)
$t0 = Get-Date

function Step($name, $block) {
    $s = Get-Date
    Write-Host "=== $name ..." -ForegroundColor Cyan
    & $block
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
    Write-Host ("=== $name done in {0:n1} min" -f ((Get-Date) - $s).TotalMinutes)
}

# 1) SAPRA adapters, both sites. --save-ybase is required by the ablation script.
foreach ($H in $horizons) {
    Step "Trung Nam adapters H=$H" {
        py code/trungnam/train.py --config "code/configs/sapra_h$H.json" `
            --all-backbones --save-ybase *> (Join-Path $logs "tn_h$H.log")
    }
}
foreach ($H in $horizons) {
    Step "DKASC adapters H=$H" {
        py code/dkasc/train_dkasc.py --all-backbones --horizon $H `
            *> (Join-Path $logs "dkasc_h$H.log")
    }
}

# 2) Raw / Backbone+Physics / SAPRA on identical windows -> the main tables.
Step "physics control" {
    py code/paper/physics_control.py --site both --all-horizons --all-backbones `
        *> (Join-Path $logs "physics_control.log")
}

# 3) Component knock-outs and NWP release-lag sensitivity.
Step "ablation (LSTM H=48)" {
    py code/paper/ablation_components.py *> (Join-Path $logs "ablation.log")
}
foreach ($H in @(48, 168)) {
    Step "NWP-lag TN H=$H" {
        py code/paper/ablation_nwp_lag_tn.py --backbone LSTM --horizon $H `
            *> (Join-Path $logs "nwplag_tn_h$H.log")
    }
    Step "NWP-lag DKASC H=$H" {
        py code/paper/ablation_nwp_lag_dk.py --backbone LSTM --horizon $H `
            *> (Join-Path $logs "nwplag_dkasc_h$H.log")
    }
}

# 4) Figures read the same artifacts as the tables, so they cannot drift.
Step "figures" { py code/paper/make_paper_figs.py *> (Join-Path $logs "figures.log") }

Write-Host ("`n=== ALL DONE in {0:n0} min" -f ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Green
Write-Host "Next: py code\paper\emit_paper_tables.py  -> paste rows into report\report.tex"
