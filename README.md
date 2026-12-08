# SAPRA: Source-Aware Physics-Guided Residual Adaptation

SAPRA is a lightweight post-processing adapter for solar power forecasting. It combines the output of a frozen SCADA-based forecasting model with numerical weather prediction (NWP). The adapter has 2,657 trainable parameters for the two-channel Site VN model and 2,493 for the single-channel DKASC model.

- [Paper (PDF)](report/report.pdf) and [LaTeX source](report/report.tex)
- [Architecture guide](docs/SAPRA_ARCHITECTURE.md)
- [Experiment and figure scripts](code/paper/README.md)
- [Research talk (PDF)](presentation/sapra_presentation.pdf)

## How it works

1. A frozen forecasting backbone predicts hourly power from recent SCADA measurements.
2. An NWP calibrator maps forecast weather to the plant's power scale.
3. For each 24-hour block, a context encoder estimates how much to intervene, how to weight the two forecast sources, and how large a residual correction to allow.
4. A small residual network adds hourly corrections. A physical projection then enforces nonnegative power and sets nighttime output to zero.

The loss uses peak-weighted pinball loss, a symmetric MAE term, a penalty on positive pre-projection nighttime output, and a penalty on unnecessary intervention. The backbone stays frozen throughout adapter training.

## Evaluation

The paper evaluates six forecasting backbones at horizons of 24, 48, 72, 168, and 336 hours. It compares Raw forecasts, Backbone+Physics forecasts with the same output constraints as SAPRA, and full SAPRA forecasts. Both sites are evaluated on AC power.

| Site | Dataset and test period | Configurations with lower MAE than Backbone+Physics | Mean MAE reduction at 336 h |
| --- | --- | ---: | ---: |
| Site VN | Private PV plant in Vietnam. Test period January–February 2026. | 29/30 | 23.8% |
| DKASC | Desert Knowledge Australia Solar Centre, Alice Springs. Test period 2024–2025. | 28/30 | 19.3% |

SAPRA reduced Peak MAE in all 60 configurations. Peak MAE uses the errors at AC targets above the 90th percentile of positive AC targets, pooled across test windows and lead times for each site and horizon. The main NWP experiments use retrospective weather inputs. The paper describes the controls and the limits of interpreting these results as operational forecasts.

## Quick start

Use Python in an environment with the packages listed in the requirements file. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

### Site VN

The private SCADA inputs and checkpoints are stored outside Git. The Site VN pipeline reads prepared data from `data/site_vn/` and writes checkpoints to `checkpoints/site_vn/`.

```bash
python code/site_vn/prepare_data.py download-nwp
python code/site_vn/prepare_data.py all
python code/site_vn/train.py --config code/configs/sapra_h24.json --backbone LSTM
python code/site_vn/train.py --config code/configs/sapra_h168.json --all-backbones
python code/site_vn/analyze.py all
```

### DKASC

Place the annual DKASC facility data files in `data/raw/` before running the preparation command.

```bash
python code/dkasc/prepare_dkasc.py --diagnostics
python code/dkasc/download_nwp_dkasc.py
python code/dkasc/build_merged_dkasc.py
python code/dkasc/train_dkasc.py --all-backbones --horizon 24
```

The DKASC backbone uses 2015–2022 data. The adapter uses the 2021–2022 overlap with available weather forecasts. Validation uses 2023, and testing uses 2024–2025.

### Paper and checks

The paper scripts use trained checkpoints and cached results. See the [paper workflow](code/paper/README.md) for script dependencies and expected artifacts.

```bash
python code/paper/verify_paper.py
cd report
latexmk -xelatex report.tex
```

On Linux or macOS, run the tests from the repository root with `PYTHONPATH=code python -m unittest discover -s tests`. In PowerShell, set `$env:PYTHONPATH = 'code'` before running `python -m unittest discover -s tests`.

## Repository layout

| Path | Contents |
| --- | --- |
| [code/adapter/](code/adapter/) | SAPRA adapter |
| [code/backbones/](code/backbones/) | Six forecasting backbones and their registry |
| [code/site_vn/](code/site_vn/) | Site VN data preparation, training, and analysis |
| [code/dkasc/](code/dkasc/) | DKASC data preparation and training |
| [code/paper/](code/paper/) | Evaluation, figure generation, and verification |
| [report/](report/) | Journal manuscript, PDF, and figures |
| [presentation/](presentation/) | Beamer sources, slides, and speaker notes |
| [docs/archive/](docs/archive/) | Historical proposals and research notes |

Paths, column indices, and dataset layouts are centralized in [code/schema.py](code/schema.py). Datasets, checkpoints, and training logs are kept outside Git.
