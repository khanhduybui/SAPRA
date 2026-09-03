#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Full Trung Nam retrain for REPRODUCIBILITY.
#
# Why: the committed TN checkpoints (2026-06-12) were trained on an NWP/data
# vintage that was overwritten when the merged data was rebuilt (2026-06-13,
# and again 2026-07-22 "leadmatched"). The frozen adapters therefore do NOT
# reproduce the paper gains on the current data (recompute gave +4-15% vs the
# paper's +29-60%; H24 even negative). The original data is gone (gitignored,
# no backup), so the only fix is to retrain on the CURRENT data.
#
# Data: uses the REGULAR current NWP (merged_scada_nwp*.csv). A fully leak-free
# retrain is NOT possible: the leak-free "leadmatched" NWP exists only for the
# h168 tier (missing h24/h336), has no builder script, and h336 leak-free is
# impossible in principle (needs 14-day-ahead forecasts; Open-Meteo Previous-
# Runs tops out at 7 days). The honest upper-bound framing + NWP-lag ablation
# already in the paper cover the leakage caveat.
#
# The original paper checkpoints are backed up under _paper_backup_20260819/.
#
# Run overnight, from the repo root:
#     bash code/trungnam/retrain_all.sh
# Resume after an interruption: the per-config logs show what finished; just
# rerun — completed configs are recomputed (safe, deterministic) or comment out
# the finished (H, backbone) pairs.
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs

BACKBONES=(iTransformer LSTM DLinear TSMixer ChebyKAN NHiTS)
HORIZONS=(24 48 72 168 336)

START=$(date +%s)
for H in "${HORIZONS[@]}"; do
  for BB in "${BACKBONES[@]}"; do
    LOG="logs/retrain_${BB}_h${H}.log"
    echo "=== $(date '+%Y-%m-%d %H:%M:%S')  train H=${H}  ${BB}  -> ${LOG}"
    PYTHONIOENCODING=utf-8 py code/trungnam/train.py \
      --config "code/configs/sapra_h${H}.json" \
      --backbone "${BB}" \
      --force-train-backbone \
      --save-ybase \
      > "${LOG}" 2>&1
    STATUS=$?
    if [ "${STATUS}" -ne 0 ]; then
      echo "    !! FAILED (exit ${STATUS}) — see ${LOG}"
    else
      tail -n 1 "${LOG}"
    fi
  done
done
echo "=== ALL DONE in $(( ($(date +%s) - START) / 60 )) min ==="
echo "Next: py code/trungnam/analyze.py all   then   py code/paper/make_paper_figs.py"
echo "      then update report tables/figures to the new reproducible numbers."
