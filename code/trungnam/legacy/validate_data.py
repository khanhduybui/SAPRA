"""Validate SAPRA dataset schema and merge consistency.

Usage:
    py code/validate_data.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema import (
    MAIN_DATASET_PATH,
    MERGED_H168_PATH,
    MERGED_H24_PATH,
    MERGED_H336_PATH,
    NWP_FULL24H_PATH,
    NWP_LEADS_H168,
    NWP_LEADS_H24,
    NWP_LEADS_H336,
    NWP_VARS,
    NWP_VARS_PER_STEP,
    SCADA_COLS,
    SYNTHETIC_COL,
    TARGET_COLUMNS,
    TIMESTAMP_COL,
    drop_auxiliary_columns,
    merged_nwp_column_names,
    target_indices,
)


MERGED_VARIANTS = (
    (MERGED_H24_PATH, NWP_LEADS_H24, "leads_first"),
    (MERGED_H168_PATH, NWP_LEADS_H168, "vars_first"),
    (MERGED_H336_PATH, NWP_LEADS_H336, "vars_first"),
)


def assert_no_nan_inf(df: pd.DataFrame, name: str) -> None:
    numeric = df.select_dtypes(include=[np.number])
    if numeric.isna().any().any():
        raise ValueError(f"{name}: contains NaN")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"{name}: contains inf")


def validate_main_dataset() -> None:
    df = pd.read_csv(MAIN_DATASET_PATH, parse_dates=[TIMESTAMP_COL])
    features = drop_auxiliary_columns(df)
    if features.shape[1] != SCADA_COLS:
        raise ValueError(f"main_dataset: expected {SCADA_COLS} features, got {features.shape[1]}")

    idx = target_indices(list(features.columns), context="main_dataset")
    if tuple(TARGET_COLUMNS) != tuple(features.columns[i] for i in idx):
        raise ValueError("main_dataset: target index/name mismatch")

    delta = df[TIMESTAMP_COL].diff().dropna()
    if not (delta == pd.Timedelta(hours=1)).all():
        raise ValueError("main_dataset: timestamp continuity is not hourly")
    if df[TIMESTAMP_COL].duplicated().any():
        raise ValueError("main_dataset: duplicated timestamps")
    assert_no_nan_inf(features, "main_dataset")

    dark_mask = (
        ((df[TIMESTAMP_COL].dt.hour < 6) | (df[TIMESTAMP_COL].dt.hour >= 18))
        & (df["RADIATION (W/m2)_max"] <= 5.0)
        & (df["Global Radiation_max"] <= 5.0)
    )
    dark_abs_ac = float(df.loc[dark_mask, "sum AC_mean"].abs().mean())
    dark_gt_1kw = int((df.loc[dark_mask, "sum AC_mean"].abs() > 1000.0).sum())

    synthetic_count = int(df[SYNTHETIC_COL].sum()) if SYNTHETIC_COL in df.columns else 0
    print(
        f"main_dataset: rows={len(df):,}, features={features.shape[1]}, "
        f"targets={idx}, synthetic={synthetic_count}"
    )
    print(
        f"  time={df[TIMESTAMP_COL].min()} -> {df[TIMESTAMP_COL].max()}, "
        f"dark_abs_ac_mean={dark_abs_ac:.1f} W, dark_gt_1kw={dark_gt_1kw}"
    )
    if dark_gt_1kw:
        print("  WARN: main_dataset still contains non-zero dark AC samples; rebuild raw SCADA to apply the new guard.")


def validate_nwp() -> None:
    df = pd.read_csv(NWP_FULL24H_PATH, parse_dates=["time_local"])
    missing = [name for name in NWP_VARS if name not in df.columns]
    if missing:
        raise ValueError(f"NWP full24h missing variables: {missing}")
    assert_no_nan_inf(df[list(NWP_VARS)], "NWP full24h")

    per_day = df.groupby(df["time_local"].dt.date).size()
    if int(per_day.min()) != 24 or int(per_day.max()) != 24:
        raise ValueError("NWP full24h does not have exactly 24 rows per day")

    print(
        f"NWP full24h: rows={len(df):,}, days={len(per_day):,}, "
        f"time={df['time_local'].min()} -> {df['time_local'].max()}"
    )


def validate_merged_dataset(path, n_leads: int, storage_format: str) -> None:
    df = pd.read_csv(path, parse_dates=[TIMESTAMP_COL])
    expected_cols = 1 + SCADA_COLS + n_leads * NWP_VARS_PER_STEP
    if df.shape[1] != expected_cols:
        raise ValueError(f"{path.name}: expected {expected_cols} columns, got {df.shape[1]}")
    assert_no_nan_inf(df.drop(columns=[TIMESTAMP_COL]), path.name)

    features = drop_auxiliary_columns(df)
    idx = target_indices(list(features.columns), context=path.name)
    expected_nwp_cols = merged_nwp_column_names(n_leads, storage_format)
    actual_nwp_cols = list(features.columns[SCADA_COLS:])
    if actual_nwp_cols != expected_nwp_cols:
        raise ValueError(f"{path.name}: NWP column names/order do not match {storage_format}")

    print(
        f"{path.name}: rows={len(df):,}, cols={df.shape[1]}, "
        f"format={storage_format}, targets={idx}"
    )


def main() -> None:
    validate_main_dataset()
    validate_nwp()
    for path, n_leads, storage_format in MERGED_VARIANTS:
        validate_merged_dataset(path, n_leads, storage_format)
    print("OK: dataset schema validation passed.")


if __name__ == "__main__":
    main()
