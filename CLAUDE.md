# CLAUDE.md

SAPRA (Source-Aware Physics-Guided Residual Adaptation) codebase reference.

## Project overview

**SAPRA** is a post-hoc correction adapter for solar power forecasting. It combines
forecasts from a pretrained time-series backbone (SCADA) with Numerical Weather
Prediction (NWP) calibrated to plant power scale. Instead of retraining the
backbone, SAPRA learns a lightweight selective mechanism (~2,900 params):
- **Keep path** (identity, 0 params) — prevents day regression
- **Correct path** (NWP-guided) — learned source trust λ + residual δ
- **Daily routing** — decisions at day level, not per hour
- **Physical projection** — hard constraints: night=0, power≥0

**Two plants evaluated (cross-site generalization):**
- **Trung Nam** (Ninh Thuận, VN, 458 kWp, AC+DC): 6 backbones × 5 horizons.
  Avg MAE gain +10.6% → +60.2%, R² 0.89→0.96, peak gain 46–75%.
- **DKASC** (Alice Springs, AU, ~235 kW, AC only, 10 yr): 6 backbones × 5 horizons.
  Peak gain positive on all 30 configs (+32%→+79%), MAE gain positive 28/30
  (avg +3.4% → +20.6%).

**Paper**: `report/report.pdf` (source: `report/report.tex`, two-column IEEEtran, XeLaTeX).

## Runtime

Use the **`py`** launcher (not `python`/`python3` — those hit the Windows Store
alias stub on this machine). `py` → Python 3.13 with torch+CUDA, pandas, matplotlib.
Run all commands from the project root.

## Commands

```bash
# ---- Trung Nam pipeline ----
py code/trungnam/prepare_data.py all                 # raw -> merge -> validate
py code/trungnam/train.py --config code/configs/sapra_h24.json --backbone LSTM
py code/trungnam/train.py --config code/configs/sapra_h168.json --all-backbones
py code/trungnam/analyze.py all                      # ablation/stratified/final

# ---- DKASC pipeline ----
py code/dkasc/prepare_dkasc.py --diagnostics         # raw 5-min -> hourly site AC (QC)
py code/dkasc/download_nwp_dkasc.py                  # GFS forecast (2021+) for Alice Springs
py code/dkasc/build_merged_dkasc.py                  # merge SCADA(16) + NWP (h24/h168/h336)
py code/dkasc/train_dkasc.py --all-backbones --horizon 24   # one horizon, all backbones

# ---- Paper figures ----
py code/paper/make_paper_figs.py                   # -> report/images/fig_*.png
```

## Architecture

### Training (2-phase)

```
Phase 1: Backbone (25 epochs, AdamW+ReduceLROnPlateau, symmetric L1)
    ↓ frozen
Phase 2: SAPRA adapter (50 epochs, AdamW+CosineAnnealing, early stop=12)
```

For DKASC, backbone and adapter train on *different* year ranges because NWP only
exists 2021+: backbone (SCADA-only) trains 2015–2022 / val 2023; adapter (needs NWP)
trains 2021–2022 / val 2023 / test 2024–2025. Both share one backbone → fair test.

### SAPRA adapter ([adapter/spara.py](code/adapter/spara.py))

```
x_scada [B,L,Ds] → Backbone(frozen) → y_base [B,H,C]
x_nwp   [B,H,13] → NWP Calibrator   → y_nwp  [B,H,C]

DAILY (D=H/24): z_day → Encoder → gate, λ, A
HOURLY:          m_h    → MLP_nano → r_h

E_keep = y_base
E_corr = λ·y_base + (1-λ)·y_nwp + γ·A·tanh(r_h)·s_h
y_raw  = y_base + gate·(E_corr - y_base)
y      = (1-m_night)·ReLU(y_raw)
```

`Ds`/`C` are dataset-specific (Trung Nam: 29/2; DKASC: 16/1). The adapter is
target-dim-agnostic via `SapraConfig`. See `docs/SAPRA_ARCHITECTURE.md`.

### Loss ([spara_loss.py](code/spara_loss.py))

```
L = L_forecast + 0.25·L_l1 + 0.05·L_night + 0.01·L_keep
L_forecast = peak-weighted pinball(τ=0.90)
```

### Backbones ([backbones/](code/backbones/))

Registry: `build_backbone(name, lookback, horizon, input_dim, target_indices, **kwargs)`.
LSTM (BiLSTM+RevIN), DLinear, iTransformer, TimeKAN, TSMixer, NHiTS.

## Data

### Trung Nam
`data/trungnam/main_dataset.csv` — 29 features, ~10k hourly rows, 2025-01→2026-02.
Targets `sum AC_mean`/`sum DC_mean` (feature indices 11, 15), peak ~458 kW.
NWP: 13 GFS vars (Open-Meteo archive) at 11.64°N, 108.94°E.

### DKASC
`data/dkasc/main_dataset_dkasc.csv` — 16 features, 94,864 hourly rows, 2015→2026.
Target = site AC (sum of all module Active_Power), index 8, peak ~235 kW.
Built from `data/raw/Alice_Springs_20{15..25}.csv` (5-min facility dumps) with QC
(clip 100 kW/channel, 400 kW/site, night=0 via GHI<5). NWP: GFS *forecast* archive
(Open-Meteo historical-forecast-api, 2021+) at 23.76°S, 133.87°E.

### Merged layout (both sites)
Row = SCADA features at T + NWP for T+1..T+N_leads (13 vars/lead). Storage:
h24 leads-first (H≤24, L=24); h168/h336 vars-first (H≤168/336, L=72).

## File map

```
code/
├── schema.py utils.py data.py metrics.py spara_loss.py   shared core (import root)
├── adapter/spara.py        SAPRA adapter
├── backbones/              6 backbone implementations
├── configs/                5 JSON configs (H=24/48/72/168/336)
├── trungnam/               prepare_data · train · analyze · legacy/ (build+analysis backend)
├── dkasc/                  prepare_dkasc · download_nwp_dkasc · build_merged_dkasc · train_dkasc
├── figures/                make_paper_figs.py (paper PNGs)
└── archive/                superseded one-off scripts
data/         raw/ (Alice_Springs, final_merged) · trungnam/ · dkasc/     [gitignored]
checkpoints/  trungnam/ (*_Hybrid, SAPRA) · dkasc/ (DKASC_backbone, SAPRA_DKASC)  [gitignored]
report/       report.tex/.pdf (journal paper) + main.tex (thesis) + images/ + fonts
docs/         SAPRA_ARCHITECTURE.md + archive/ (old proposals/plans)
figures/      generated result plots (top-level)   [gitignored]
presentation/ beamer slides
logs/         training logs                          [gitignored]
```

Paths are centralized in `code/schema.py` (`TRUNGNAM_DATA_DIR`, `DKASC_DATA_DIR`,
`TRUNGNAM_CKPT_DIR`, `DKASC_CKPT_DIR`, …). Pipeline scripts under `code/<site>/`
add `code/` to `sys.path` to import the shared core.

## Design constraints

- **No backbone modification** — adapter only needs y_base output
- **Frozen backbone** — primary setting
- **Chronological split** — no shuffle, no leakage (per-site, see Training above)
- **Deterministic training** enabled
- **Outage/curtailment days kept** — model learns to treat gaps as noise
```
