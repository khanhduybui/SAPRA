"""Shared dataset schema and path helpers for SAPRA.

Keeping column names and positional indices in one place prevents silent
target drift when the CSV layout changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


# code/schema.py -> project root is two levels up (kept at code/ so ROOT is stable).
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TRUNGNAM_DATA_DIR = DATA_DIR / "trungnam"
DKASC_DATA_DIR = DATA_DIR / "dkasc"

CHECKPOINT_DIR = ROOT / "checkpoints"
TRUNGNAM_CKPT_DIR = CHECKPOINT_DIR / "trungnam"
DKASC_CKPT_DIR = CHECKPOINT_DIR / "dkasc"

FIGURE_DIR = ROOT / "figures"

# Backward-compatible aliases used by the Trung Nam pipeline scripts.
DATASET_DIR = TRUNGNAM_DATA_DIR
PLOT_DIR = FIGURE_DIR

MAIN_DATASET_PATH = TRUNGNAM_DATA_DIR / "main_dataset.csv"
RAW_SCADA_PATH = RAW_DATA_DIR / "final_merged_data_2025_2026.csv"
NWP_DAYTIME_PATH = TRUNGNAM_DATA_DIR / "gfs_forecast_hourly_20250101_20260228.csv"
NWP_FULL24H_PATH = TRUNGNAM_DATA_DIR / "gfs_forecast_hourly_20250101_20260228_full24h.csv"
MERGED_H24_PATH = TRUNGNAM_DATA_DIR / "merged_scada_nwp.csv"
MERGED_H168_PATH = TRUNGNAM_DATA_DIR / "merged_scada_nwp_h168.csv"
MERGED_H336_PATH = TRUNGNAM_DATA_DIR / "merged_scada_nwp_h336.csv"

TIMESTAMP_COL = "timestamp"
SYNTHETIC_COL = "is_synthetic"

SCADA_COLS = 29
NWP_START = SCADA_COLS
NWP_LEADS_H24 = 24
NWP_LEADS_H168 = 168
NWP_LEADS_H336 = 336

TARGET_COLUMNS = ("sum AC_mean", "sum DC_mean")
AC_TARGET_COL = TARGET_COLUMNS[0]
DC_TARGET_COL = TARGET_COLUMNS[1]
AC_TARGET_INDEX = 11
DC_TARGET_INDEX = 15
TARGET_INDICES = (AC_TARGET_INDEX, DC_TARGET_INDEX)

RADIATION_COLUMNS = (
    "RADIATION (W/m2)_mean",
    "RADIATION (W/m2)_max",
    "RADIATION (W/m2)_min",
    "RADIATION (W/m2)_std",
    "Global Radiation_mean",
    "Global Radiation_max",
    "Global Radiation_min",
    "Global Radiation_std",
    "Plant_INV_Radiation_mean",
    "Plant_INV_Radiation_max",
    "Plant_INV_Radiation_min",
    "Plant_INV_Radiation_std",
)

REGIME_RADIATION_INDICES = (0, 4, 21)
HOUR_SIN_COL = "hour_sin"
HOUR_COS_COL = "hour_cos"
MONTH_SIN_COL = "month_sin"
MONTH_COS_COL = "month_cos"
HOUR_SIN_INDEX = 25
HOUR_COS_INDEX = 26
MONTH_SIN_INDEX = 27
MONTH_COS_INDEX = 28

DEFAULT_PEAK_CAPACITY = 458_103.0
YEAR_BOUNDARY_HOURS = 8_760

NWP_VARS = (
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "precipitation",
    "rain",
)
NWP_VARS_PER_STEP = len(NWP_VARS)
NWP_GHI_INDEX = 0
NWP_CLOUD_INDEX = 7
NWP_TEMP_INDEX = 4
NWP_PRECIP_INDEX = 11


def drop_auxiliary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-feature columns before model input."""
    return df.drop(columns=[TIMESTAMP_COL, SYNTHETIC_COL], errors="ignore")


def require_columns(
    columns: Sequence[str],
    required: Sequence[str],
    context: str = "dataset",
) -> None:
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {missing}")


def indices_for(
    columns: Sequence[str],
    names: Sequence[str],
    context: str = "dataset",
) -> tuple[int, ...]:
    require_columns(columns, names, context=context)
    return tuple(columns.index(name) for name in names)


def target_indices(columns: Sequence[str], context: str = "dataset") -> tuple[int, int]:
    return indices_for(columns, TARGET_COLUMNS, context=context)  # type: ignore[return-value]


def radiation_indices(columns: Sequence[str]) -> tuple[int, ...]:
    return tuple(columns.index(name) for name in RADIATION_COLUMNS if name in columns)


def time_feature_indices(columns: Sequence[str]) -> tuple[int, int, int, int]:
    require_columns(
        columns,
        (HOUR_SIN_COL, HOUR_COS_COL, MONTH_SIN_COL, MONTH_COS_COL),
        context="SCADA features",
    )
    return (
        columns.index(HOUR_SIN_COL),
        columns.index(HOUR_COS_COL),
        columns.index(MONTH_SIN_COL),
        columns.index(MONTH_COS_COL),
    )


def year_split_starts(
    n_rows: int,
    lookback: int,
    horizon: int,
    split_by_year: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return chronological train/val/test start indices.

    The paper split uses 2025 for train/validation and Jan-Feb 2026 for test.
    If split_by_year is false, a 60/20/20 chronological split is used.
    """
    max_start = n_rows - lookback - horizon + 1
    if max_start <= 0:
        raise ValueError("dataset is too short for the selected lookback/horizon")

    starts = np.arange(max_start)
    if not split_by_year:
        train_end = int(max_start * 0.60)
        val_end = int(max_start * 0.80)
        return starts[:train_end], starts[train_end:val_end], starts[val_end:]

    if n_rows <= YEAR_BOUNDARY_HOURS + horizon:
        raise ValueError("dataset does not extend far enough into 2026")

    train_max_start = YEAR_BOUNDARY_HOURS - lookback - horizon
    if train_max_start < 0:
        raise ValueError("lookback+horizon larger than the 2025 segment")

    train_2025 = np.arange(0, train_max_start + 1)
    n_train = int(len(train_2025) * 0.9)
    train_starts = train_2025[:n_train]
    val_starts = train_2025[n_train:]
    test_starts = np.arange(max(YEAR_BOUNDARY_HOURS - lookback, 0), max_start)
    return train_starts, val_starts, test_starts


def vars_first_nwp_to_lead_major(
    values: np.ndarray,
    horizon: int,
    full_leads: int,
    nwp_start: int = NWP_START,
    nwp_vars_per_step: int = NWP_VARS_PER_STEP,
) -> np.ndarray:
    """Convert [V0_L1..V0_Ln, V1_L1..] storage to [L1_V0..L1_Vn]."""
    expected = nwp_vars_per_step * full_leads
    nwp_part = values[:, nwp_start : nwp_start + expected]
    if nwp_part.shape[1] != expected:
        raise ValueError(
            f"expected {expected} NWP columns, got {nwp_part.shape[1]}"
        )
    scada_part = values[:, :nwp_start]
    nwp_vm = nwp_part.reshape(-1, nwp_vars_per_step, full_leads)
    nwp_lm = nwp_vm.transpose(0, 2, 1)[:, :horizon, :]
    nwp_flat = nwp_lm.reshape(-1, horizon * nwp_vars_per_step)
    return np.concatenate([scada_part, nwp_flat], axis=1).astype(np.float32)


def merged_nwp_column_names(n_leads: int, storage_format: str) -> list[str]:
    """Return NWP column names in the exact physical storage order."""
    if storage_format == "leads_first":
        return [
            f"nwp_{lead:04d}h_{var}"
            for lead in range(1, n_leads + 1)
            for var in NWP_VARS
        ]
    if storage_format == "vars_first":
        return [
            f"nwp_{var}_{lead:04d}h"
            for var in NWP_VARS
            for lead in range(1, n_leads + 1)
        ]
    raise ValueError(f"unknown NWP storage format: {storage_format}")
