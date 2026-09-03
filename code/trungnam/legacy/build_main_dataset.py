"""Process raw 1-minute SCADA data → clean hourly dataset for adapter training.

Input:  dataset/final_merged_data_2025_2026.csv (1GB, 1-min resolution, 258 cols)
Output: dataset/main_dataset.csv (~4MB, 1-hour resolution, 29 features)

Pipeline:
1. Chunked read (memory efficient for 1GB file)
2. Sum 102 inverter AC/DC channels per minute
3. Aggregate station-level weather (filter sentinel 325.14)
4. Resample 1-min → 1-hour (mean, max, min, std)
5. Fix humidity sensor errors
6. Remove outage + curtailment days
7. Add cyclic time features (hour, month)
8. Validate and save

Run:
    py code/build_main_dataset.py
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from schema import MAIN_DATASET_PATH, RAW_SCADA_PATH

RAW_PATH = RAW_SCADA_PATH
OUT_PATH = MAIN_DATASET_PATH

CHUNK_SIZE = 100_000  # ~70 hours per chunk

# Non-physical events (identified from prior analysis)
START_DATE = datetime(2025, 1, 1)
OUTAGE_DAYS = [150, 160, 167]
CURTAILMENT_DAYS = [244, 270, 271, 277, 284, 308]
REMOVE_DAYS = sorted(OUTAGE_DAYS + CURTAILMENT_DAYS)

SENTINEL_MODULE_TEMP = 325.14  # Sensor error code in module temp columns
DARK_RADIATION_THRESHOLD = 5.0


def categorize_columns(all_cols: list[str]) -> dict:
    """Classify raw columns by role."""
    inv_ac = [c for c in all_cols if "INV#" in c and " AC" in c and "BLOCK" in c]
    inv_dc = [c for c in all_cols if "INV#" in c and " DC" in c and "BLOCK" in c]

    # Station-level: "INV#X.Y Air Temp", "INV#X.Y Radiation 1/2", "INV#X.Y Module 1/2/3"
    station_air_temp = [c for c in all_cols if "INV#" in c and "Air Temp" in c]
    station_radiation = [c for c in all_cols if "INV#" in c and "Radiation" in c and "Module" not in c]
    station_module_temp = [c for c in all_cols if "INV#" in c and "Module" in c]

    return {
        "inv_ac": inv_ac,
        "inv_dc": inv_dc,
        "station_air_temp": station_air_temp,
        "station_radiation": station_radiation,
        "station_module_temp": station_module_temp,
    }


def detect_stuck_inverters(raw_path: Path, candidate_cols: list[str], sample_rows: int = 500_000) -> list[str]:
    """Identify inverters globally stuck at a constant value (rare; use per-day fn instead)."""
    sample = pd.read_csv(raw_path, nrows=sample_rows, usecols=candidate_cols)
    return [c for c in candidate_cols if sample[c].std() == 0 and sample[c].iloc[0] != 0]


def detect_frozen_inverter_dates(raw_path: Path, inv_cols: list[str]) -> dict[str, set]:
    """For each inverter, find dates where it is frozen at a non-zero constant.

    A normal inverter swings between 0 (night) and ~4500W (peak). Stuck sensors
    report the same value all day (max - min ~ 0, mean > 0). Returns
    {col: {date1, date2, ...}}.
    """
    print("\nPre-scanning for frozen inverter days...")
    parts = []
    for chunk in pd.read_csv(
        raw_path, chunksize=200_000, usecols=["Date Time"] + inv_cols
    ):
        parts.append(chunk)
    full = pd.concat(parts, ignore_index=True)
    full["date"] = pd.to_datetime(full["Date Time"], format="%d/%m/%Y %H:%M").dt.date
    grouped = full.groupby("date")[inv_cols].agg(["min", "max", "mean"])
    frozen: dict[str, set] = {}
    total_pairs = 0
    for col in inv_cols:
        spread = grouped[(col, "max")] - grouped[(col, "min")]
        mean = grouped[(col, "mean")]
        mask = (spread < 1.0) & (mean > 0.5)
        dates = set(mask.index[mask].tolist())
        if dates:
            frozen[col] = dates
            total_pairs += len(dates)
    print(f"  Found {total_pairs} (inverter, date) frozen pairs across {len(frozen)} inverters")
    if frozen:
        for col, dates in sorted(frozen.items(), key=lambda x: -len(x[1]))[:5]:
            print(f"    {col}: {len(dates)} frozen days")
    return frozen


def process_chunk(chunk: pd.DataFrame, cat: dict, frozen: dict[str, set]) -> pd.DataFrame:
    """Reduce a per-minute chunk to compact features."""
    out = pd.DataFrame()
    out["Date Time"] = chunk["Date Time"]

    # Zero out (inverter, date) pairs flagged as frozen before summing.
    if frozen:
        dates = pd.to_datetime(chunk["Date Time"], format="%d/%m/%Y %H:%M").dt.date
        chunk = chunk.copy()
        for col, frozen_dates in frozen.items():
            if col in chunk.columns:
                mask = dates.isin(frozen_dates).values
                if mask.any():
                    chunk.loc[mask, col] = 0.0

    # Some inverter sensors freeze only for a partial night, so a per-day
    # constant-value scan can miss them. When all plant radiation signals are
    # dark, any single-inverter AC/DC value above a small threshold is
    # non-physical and should not contribute to hourly plant power.
    rad_cols = [c for c in ["RADIATION (W/m2)", "Global Radiation"] if c in chunk.columns]
    inv_cols = [c for c in cat["inv_ac"] + cat["inv_dc"] if c in chunk.columns]
    if rad_cols and inv_cols:
        times = pd.to_datetime(chunk["Date Time"], format="%d/%m/%Y %H:%M")
        dark_time = (times.dt.hour < 6) | (times.dt.hour >= 18)
        dark_radiation = chunk[rad_cols].max(axis=1) <= DARK_RADIATION_THRESHOLD
        dark_mask = (dark_time & dark_radiation).values
        if dark_mask.any():
            chunk = chunk.copy()
            chunk.loc[dark_mask, inv_cols] = 0.0

    # Global weather (kept as-is per minute)
    out["RADIATION"] = chunk["RADIATION (W/m2)"]
    out["Global Radiation"] = chunk["Global Radiation"]
    out["Global Humidity"] = chunk["Global Humidity"]
    out["Global Temperature"] = chunk["Global Temperature"]
    out["Global Wind Speed"] = chunk["Global Wind Speed"]

    # Sum 102 inverters → sum_AC, sum_DC
    out["sum AC"] = chunk[cat["inv_ac"]].sum(axis=1).clip(lower=0.0)
    out["sum DC"] = chunk[cat["inv_dc"]].sum(axis=1).clip(lower=0.0)

    # Station-level radiation: mean across all station radiation sensors
    if cat["station_radiation"]:
        out["Plant_INV_Radiation"] = chunk[cat["station_radiation"]].mean(axis=1)
    else:
        out["Plant_INV_Radiation"] = np.nan

    # Station-level air temperature: mean
    if cat["station_air_temp"]:
        out["Plant_Air_Temp"] = chunk[cat["station_air_temp"]].mean(axis=1)
    else:
        out["Plant_Air_Temp"] = np.nan

    # Module temp: filter sentinel value 325.14 before averaging
    if cat["station_module_temp"]:
        mod_df = chunk[cat["station_module_temp"]].copy()
        mod_df = mod_df.where(np.abs(mod_df - SENTINEL_MODULE_TEMP) > 0.01, np.nan)
        out["Plant_Module_Temp"] = mod_df.mean(axis=1)
    else:
        out["Plant_Module_Temp"] = np.nan

    return out


def resample_hourly(per_min_df: pd.DataFrame) -> pd.DataFrame:
    """Resample per-minute aggregated data to hourly with mean/max/min/std."""
    per_min_df["timestamp"] = pd.to_datetime(per_min_df["Date Time"], format="%d/%m/%Y %H:%M")
    per_min_df = per_min_df.set_index("timestamp").drop(columns=["Date Time"])

    # Variables that need full mean/max/min/std stats
    multi_stat_cols = ["RADIATION", "Global Radiation", "sum AC", "sum DC", "Plant_INV_Radiation"]
    # Variables that only need mean
    mean_only_cols = ["Global Humidity", "Global Temperature", "Global Wind Speed", "Plant_Air_Temp", "Plant_Module_Temp"]

    parts = []
    for col in multi_stat_cols:
        if col not in per_min_df.columns:
            continue
        agg = per_min_df[col].resample("1h").agg(["mean", "max", "min", "std"])
        agg.columns = [f"{col} (W/m2)_{stat}" if "Radiation" in col or "RADIATION" in col else f"{col}_{stat}"
                       for stat in ["mean", "max", "min", "std"]]
        # Match existing naming: "RADIATION (W/m2)_mean"
        if col == "RADIATION":
            agg.columns = [f"RADIATION (W/m2)_{s}" for s in ["mean", "max", "min", "std"]]
        elif col == "Global Radiation":
            agg.columns = [f"Global Radiation_{s}" for s in ["mean", "max", "min", "std"]]
        elif col == "sum AC":
            agg.columns = [f"sum AC_{s}" for s in ["mean", "max", "min", "std"]]
        elif col == "sum DC":
            agg.columns = [f"sum DC_{s}" for s in ["mean", "max", "min", "std"]]
        elif col == "Plant_INV_Radiation":
            agg.columns = [f"Plant_INV_Radiation_{s}" for s in ["mean", "max", "min", "std"]]
        parts.append(agg)

    for col in mean_only_cols:
        if col not in per_min_df.columns:
            continue
        agg = per_min_df[col].resample("1h").mean().to_frame(f"{col}_mean")
        parts.append(agg)

    # Hours that contained at least 1 raw 1-min row are "real"; the rest will be
    # NaN-filled by resample and later interpolated. Flag the synthetic hours so
    # downstream window builders can skip them.
    raw_count = per_min_df.iloc[:, 0].resample("1h").count().rename("raw_count")

    hourly = pd.concat(parts, axis=1)
    hourly["is_synthetic"] = (raw_count.reindex(hourly.index, fill_value=0) == 0).astype(np.int8)
    return hourly


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclic time features."""
    hours = df.index.hour.values
    months = df.index.month.values
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * months / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * months / 12.0)
    return df


def remove_non_physical_events(df: pd.DataFrame) -> pd.DataFrame:
    """Drop outage and curtailment days."""
    remove_dates = set()
    for d in REMOVE_DAYS:
        date = START_DATE + timedelta(days=d)
        remove_dates.add(date.date())

    n_before = len(df)
    mask = pd.Series(df.index.date, index=df.index).isin(remove_dates)
    df = df[~mask]
    n_removed = n_before - len(df)
    print(f"  Removed {n_removed} rows from {len(REMOVE_DAYS)} non-physical event days")
    return df


def fix_humidity(df: pd.DataFrame) -> pd.DataFrame:
    """Fix humidity sensor errors: values > 200% → /100, clip [0, 100]."""
    col = "Global Humidity_mean"
    if col not in df.columns:
        return df
    n_bad = (df[col] > 200).sum()
    df[col] = df[col].where(df[col] <= 200, df[col] / 100.0)
    df[col] = df[col].clip(0.0, 100.0)
    print(f"  Fixed {n_bad} humidity sensor errors")
    return df


def main() -> None:
    print(f"Reading raw file: {RAW_PATH}")
    print(f"  Size: {RAW_PATH.stat().st_size / 1024**2:.1f} MB")

    # Detect columns from first chunk
    header_df = pd.read_csv(RAW_PATH, nrows=0)
    cat = categorize_columns(list(header_df.columns))
    print(f"\nDetected columns:")
    print(f"  Inverter AC: {len(cat['inv_ac'])}")
    print(f"  Inverter DC: {len(cat['inv_dc'])}")
    print(f"  Station Air Temp: {len(cat['station_air_temp'])}")
    print(f"  Station Radiation: {len(cat['station_radiation'])}")
    print(f"  Station Module Temp: {len(cat['station_module_temp'])}")

    # Drop stuck inverters (sensor frozen at constant offset, e.g. BLOCK 12 INV#4)
    stuck_ac = detect_stuck_inverters(RAW_PATH, cat["inv_ac"])
    stuck_dc = detect_stuck_inverters(RAW_PATH, cat["inv_dc"])
    if stuck_ac or stuck_dc:
        print(f"\nDropping {len(stuck_ac)} stuck AC + {len(stuck_dc)} stuck DC inverters:")
        for c in stuck_ac + stuck_dc:
            print(f"  {c}")
        cat["inv_ac"] = [c for c in cat["inv_ac"] if c not in stuck_ac]
        cat["inv_dc"] = [c for c in cat["inv_dc"] if c not in stuck_dc]

    # Per-day frozen detection (catches inverters stuck only on some days, e.g.
    # BLOCK 12 INV#4 frozen Jan-Feb 2025 then recovers).
    frozen = detect_frozen_inverter_dates(RAW_PATH, cat["inv_ac"] + cat["inv_dc"])

    # Process in chunks
    print(f"\nProcessing in chunks of {CHUNK_SIZE} rows...")
    chunks_out = []
    n_total_in = 0
    for chunk_idx, chunk in enumerate(pd.read_csv(RAW_PATH, chunksize=CHUNK_SIZE)):
        chunks_out.append(process_chunk(chunk, cat, frozen))
        n_total_in += len(chunk)
        print(f"  Chunk {chunk_idx + 1}: {len(chunk)} rows (total: {n_total_in:,})")

    per_min_df = pd.concat(chunks_out, ignore_index=True)
    print(f"\nPer-minute aggregated: {len(per_min_df):,} rows × {len(per_min_df.columns)} cols")

    # Resample to hourly
    print(f"\nResampling to hourly...")
    hourly = resample_hourly(per_min_df)
    print(f"  Hourly: {len(hourly):,} rows × {len(hourly.columns)} cols")

    # Fix humidity
    hourly = fix_humidity(hourly)

    # NOTE: Outage and curtailment days are kept to preserve time continuity.
    # Removing them would create gaps that corrupt sliding windows
    # (lookback=336 + horizon=24 needs 360 consecutive hours).
    # Model learns to handle these as noise; adapter routing may even help.

    # Add time features
    hourly = add_time_features(hourly)

    # Reorder columns to match prior schema
    expected_order = [
        "RADIATION (W/m2)_mean", "RADIATION (W/m2)_max", "RADIATION (W/m2)_min", "RADIATION (W/m2)_std",
        "Global Radiation_mean", "Global Radiation_max", "Global Radiation_min", "Global Radiation_std",
        "Global Humidity_mean", "Global Temperature_mean", "Global Wind Speed_mean",
        "sum AC_mean", "sum AC_max", "sum AC_min", "sum AC_std",
        "sum DC_mean", "sum DC_max", "sum DC_min", "sum DC_std",
        "Plant_Module_Temp_mean", "Plant_Air_Temp_mean",
        "Plant_INV_Radiation_mean", "Plant_INV_Radiation_max", "Plant_INV_Radiation_min", "Plant_INV_Radiation_std",
        "hour_sin", "hour_cos", "month_sin", "month_cos",
        "is_synthetic",
    ]
    available = [c for c in expected_order if c in hourly.columns]
    extra = [c for c in hourly.columns if c not in expected_order]
    hourly = hourly[available + extra]

    # Fill NaN from sentinel filtering with interpolation (preserve continuity)
    n_with_nan = hourly.isna().any(axis=1).sum()
    print(f"\n  Rows with NaN: {n_with_nan} (interpolating, not dropping)")
    hourly = hourly.interpolate(method="linear", limit_direction="both")
    hourly = hourly.fillna(0.0)  # edge case safety

    # Final validation
    print(f"\nFinal dataset: {len(hourly):,} rows × {len(hourly.columns)} cols")
    print(f"  Time range: {hourly.index[0]} -> {hourly.index[-1]}")
    print(f"  AC range: [{hourly['sum AC_mean'].min():.0f}, {hourly['sum AC_mean'].max():.0f}] W")
    print(f"  Humidity range: [{hourly['Global Humidity_mean'].min():.1f}, {hourly['Global Humidity_mean'].max():.1f}] %")
    print(f"  Radiation range: [{hourly['RADIATION (W/m2)_mean'].min():.1f}, {hourly['RADIATION (W/m2)_mean'].max():.1f}] W/m2")

    # Save
    # Save with timestamp preserved as a column so downstream code can map
    # predictions back to absolute time. data.py only consumes feature columns
    # by name, so the extra "timestamp" column is harmless to model training.
    hourly.index.name = "timestamp"
    hourly.to_csv(OUT_PATH, index=True)
    print(f"\nSaved: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
