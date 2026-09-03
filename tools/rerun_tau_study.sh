#!/usr/bin/env bash
# Re-run the pinball-tau sensitivity study under the active night rule
# (SAPRA_NIGHT_RULE, default "clock") so it is comparable with the main grid.
#
# Writes to *_clock_tau0{50,90}_* checkpoints; the main-grid adapters
# (SAPRA_<bb>_<L>_<H>_adapter_best.pt) are never touched because --run-tag
# appends a suffix. Backbones are reused, not retrained.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs/rebuild

for TAU in 090 050; do
    T="0.${TAU:1:2}"
    for H in 24 336; do
        echo "=== Trung Nam H=$H tau=$T"
        py code/trungnam/train.py --config "code/configs/sapra_h$H.json" \
            --backbone LSTM --loss-tau "$T" --run-tag "clock_tau$TAU" --reuse-ybase \
            > "logs/rebuild/tau_tn_h${H}_$TAU.log" 2>&1
        echo "=== DKASC H=$H tau=$T"
        py code/dkasc/train_dkasc.py --backbone LSTM --horizon "$H" \
            --loss-tau "$T" --run-tag "clock_tau$TAU" --reuse-ybase \
            > "logs/rebuild/tau_dkasc_h${H}_$TAU.log" 2>&1
    done
done
echo "=== TAU STUDY DONE"
