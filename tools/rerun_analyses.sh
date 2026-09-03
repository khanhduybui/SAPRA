#!/usr/bin/env bash
# Regenerate every analysis table under the active night rule (SAPRA_NIGHT_RULE).
# Assumes the adapters and physics_control artifacts are already up to date.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs/rebuild
for H in 48 168; do
    echo "=== NWP-lag TN H=$H"
    py code/paper/ablation_nwp_lag_tn.py --backbone LSTM --horizon "$H" \
        > "logs/rebuild/nwplag_tn_h$H.log" 2>&1
    echo "=== NWP-lag DKASC H=$H"
    py code/paper/ablation_nwp_lag_dk.py --backbone LSTM --horizon "$H" \
        > "logs/rebuild/nwplag_dkasc_h$H.log" 2>&1
done
echo "=== component knock-outs (LSTM H=48)"
py code/paper/ablation_components.py > logs/rebuild/ablation.log 2>&1
echo "=== simple NWP baselines (6 backbones, H=48)"
py code/paper/ablation_baselines.py > logs/rebuild/ablation_baselines.log 2>&1
echo "=== ALL ANALYSES DONE"
