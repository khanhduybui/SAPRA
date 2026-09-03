# AGENTS.md

This file provides guidance to Qoder (qoder.com) when working with code in this repository.

## Project Summary

SAPRA (Source-Aware Physics-Guided Residual Adaptation) is a lightweight post-hoc correction adapter (~2,900 params) for solar power forecasting. It sits on top of a frozen time-series backbone (SCADA) and uses NWP (Numerical Weather Prediction) to correct forecasts. The research targets a 458 kWp solar plant in Ninh Thuan, Vietnam.

**Paper**: `Report/report.tex` (LaTeX thesis in Vietnamese). Compiled PDF: `Report/report.pdf`.

## Commands

All commands run from project root. No test suite exists.

```bash
# Setup
pip install -r requirements.txt   # numpy, pandas, torch, matplotlib, scipy, requests

# Data pipeline (sequential stages)
python code/prepare_data.py raw          # Raw 1-min SCADA -> hourly main_dataset.csv
python code/prepare_data.py download-nwp # Download GFS forecasts from Open-Meteo API
python code/prepare_data.py merge        # Merge SCADA + NWP into horizon-specific CSVs
python code/prepare_data.py validate     # Validate schema/merge consistency
python code/prepare_data.py all          # Runs raw -> merge -> validate

# Training (2-phase: backbone then adapter)
python code/train.py --config code/configs/sapra_h24.json --backbone LSTM
python code/train.py --config code/configs/sapra_h48.json --all-backbones
python code/train.py --config code/configs/sapra_h336.json --all-backbones --force-train-backbone

# Analysis (report tables/figures)
python code/analyze.py ablation      # Ablation study
python code/analyze.py stratified    # Stratified by power quantile
python code/analyze.py final         # Final summary tables
python code/analyze.py all           # All of the above
```

## Architecture

### Two-Phase Training Pipeline

```
Phase 1: Backbone (25 epochs, AdamW + ReduceLROnPlateau, symmetric L1 loss)
    SCADA [B,L,29] -> backbone -> y_base [B,H,2]   (AC + DC power)
    Saved to checkpoint/{name}_Hybrid/{name}_Hybrid_{L}_{H}_backbone_best.pt

Phase 2: SAPRA adapter (50 epochs, AdamW + CosineAnnealing, early stop patience=12)
    Backbone frozen. y_base precomputed and cached.
    Adapter trains on (x_window, y_base, y_true) triplets.
    Saved to checkpoint/SAPRA/SAPRA_{name}_{L}_{H}_adapter_best.pt
```

### SAPRA Adapter (`code/adapter/spara.py`)

The core module. Forward pass flow:

```
x_scada [B,L,29] --> Backbone(frozen) --> y_base [B,H,2]
x_nwp   [B,H,13] --> NWP Calibrator (MLP 13->16->2) --> y_nwp [B,H,2]

DAILY LEVEL (D=H/24):
  z_day = [nwp_summary(6), regime_emb(8), disagreement(3), time(5)]  -> [B,D,22]
  daily_encoder -> gate g_d, source trust lambda_d, amplitude A_d

HOURLY LEVEL:
  m_h = [GHI, cloud, precip, delta_GHI, hour_sin, hour_cos, disagree, daylight] -> [B,H,8]
  nano_net -> r_h

COMBINE:
  delta_h = gamma * A_d * tanh(r_h) * s_h     (residual correction)
  E_keep  = y_base                              (identity path)
  E_corr  = lambda*y_base + (1-lambda)*y_nwp + delta_h   (correction path)
  y_raw   = y_base + g_d * (E_corr - y_base)   (selective gating)
  y_pred  = (1 - m_night) * ReLU(y_raw)         (physical projection)
```

Output is a `SapraOutput` dataclass with `y_pred`, `y_raw`, `gate`, `lambda_val`, `amplitude`, `y_nwp`, `m_night`.

### Loss (`code/spara_loss.py`)

```
L = L_forecast + 0.25*L_l1 + 0.05*L_night + 0.01*L_keep

L_forecast = peak-weighted asymmetric pinball (tau=0.90)
             weight = m_day * (1 + 4*sigmoid((y/P_peak - 0.70)/0.04))
L_l1       = standard MAE anchor
L_night    = penalizes positive raw output at night (before projection)
L_keep     = mean(gate), encourages respecting backbone when NWP has no signal
```

### Backbone Registry (`code/backbones/`)

Registry pattern: `build_backbone(name, lookback=, horizon=, input_dim=, target_indices=, **kwargs)`.
Each backbone file exports a `build_{name}` factory decorated with `@register_backbone`.

| Backbone | File | Mechanism |
|---|---|---|
| iTransformer | `itransformer.py` | Channel-as-token attention |
| LSTM | `lstm.py` | Bidirectional LSTM + RevIN |
| DLinear | `dlinear.py` | Series decomposition + linear |
| TSMixer | `tsmixer.py` | Time + feature mixing MLPs |
| TimeKAN | `timekan.py` | Multi-scale pool + Chebyshev KAN |
| NHiTS | `nhits.py` | Hierarchical interpolation |

### Schema (`code/schema.py`)

Single source of truth for column names, positional indices, file paths, and NWP layout. Key constants:

- `SCADA_COLS = 29` -- number of SCADA feature columns
- `NWP_START = 29` -- NWP columns start right after SCADA
- `NWP_VARS_PER_STEP = 13` -- 13 GFS weather variables per forecast lead
- Target columns: `("sum AC_mean", "sum DC_mean")` at data indices `(11, 15)` (after dropping timestamp + is_synthetic)
- Hour encoding: `hour_sin` at index 25, `hour_cos` at index 26
- Year boundary: `YEAR_BOUNDARY_HOURS = 8760` (all of 2025)

Two NWP storage formats exist in merged CSVs:
- **leads_first** (`merged_scada_nwp.csv`, H<=24): `[nwp_0001h_var1, nwp_0001h_var2, ..., nwp_0024h_var13]`
- **vars_first** (`merged_scada_nwp_h168.csv`, `merged_scada_nwp_h336.csv`): `[nwp_var1_0001h, ..., nwp_var1_0168h, nwp_var2_0001h, ...]`

`vars_first_nwp_to_lead_major()` in schema.py converts vars_first to lead_major at load time.

### Data Split

Chronological, no shuffle:
- **Train**: first 90% of 2025 hours
- **Val**: last 10% of 2025 hours
- **Test**: Jan-Feb 2026 (hours 8760+)

Controlled by `year_split_starts()` in `schema.py`.

### Horizon-to-Dataset Routing (in `train.py`)

| Horizon | Dataset file | NWP leads | Storage | Lookback |
|---|---|---|---|---|
| H <= 24 | `merged_scada_nwp.csv` | 24 | leads_first | L=24 |
| H <= 168 | `merged_scada_nwp_h168.csv` | 168 | vars_first | L=72 |
| H <= 336 | `merged_scada_nwp_h336.csv` | 336 | vars_first | L=72 |

### Config Files (`code/configs/`)

Five JSON configs: `sapra_h24.json`, `sapra_h48.json`, `sapra_h72.json`, `sapra_h168.json`, `sapra_h336.json`. They specify training hyperparameters, backbone lists, and adapter params. CLI args override config values.

### Analysis Scripts (`code/legacy/`)

`analyze.py` dispatches to legacy scripts:
- `ablation.py` -- knock-out variants (w/o gate, w/o lambda, w/o delta, etc.)
- `stratified_analysis.py` -- NWP calibrator contribution by power quantile
- `final_analysis.py` -- final summary tables for the report

## Key Design Constraints

- **Backbone is always frozen** during adapter training. Adapter only sees `y_base` output, never backbone internals.
- **Night = [18:00, 06:00)** -- hard zero-power constraint via physical projection.
- **Gate bias** defaults to positive (prefer keep path at initialization).
- **Deterministic training** is configurable per config (`"deterministic": true`).
- The `result/` directory contains legacy Hybrid experiment artifacts, NOT SAPRA results. Ignore it.

## Report (LaTeX)

`Report/report.tex` uses a custom `hust-thesis` document class (`Report/hust-thesis.cls`). The thesis is written in Vietnamese with `\documentclass[vi]{hust-thesis}`. Images referenced in the report live in `Report/images/`. Build with standard LaTeX toolchain (latexmk configured in `Report/.latexmkrc`).
