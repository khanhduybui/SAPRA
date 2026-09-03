"""Ingest DKASC (Desert Knowledge Australia Solar Centre, Alice Springs) raw
5-minute facility dumps into an hourly SAPRA main_dataset.

Target definition (locked with user): whole-site AC = sum of every module's
Active_Power channel (M1..M20, all phases), excluding MasterMeter (which is the
site total meter and would double count). DKASC has no DC channel -> target_dim=1.

Quality control (DKASC raw is spiky):
  - coerce numeric, clip per-channel negatives to 0 (meter noise)
  - clip per-channel to CHANNEL_CAP_KW and site sum to SITE_CAP_KW (physical
    ceilings; 2015 clean site max ~299 kW so 400 kW leaves headroom while the
    later-year MW-scale spikes get removed)
  - force site AC to 0 when GHI < NIGHT_GHI (nighttime sensor noise)

Output columns (hourly), see DKASC_COLUMNS below. Radiation-like features are
placed first so regime indices are stable.

Usage:
    py code/prepare_dkasc.py                 # build hourly main_dataset_dkasc.csv
    py code/prepare_dkasc.py --diagnostics   # build + print QC diagnostics
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw"          # Alice_Springs_*.csv live here
DKASC_DIR = ROOT / "data" / "dkasc"      # processed DKASC outputs
OUT_PATH = DKASC_DIR / "main_dataset_dkasc.csv"

# Weather station channels (single station: prefix 101_DKA_WeatherStation_)
W_GHI = "101_DKA_WeatherStation_Global_Horizontal_Radiation"
W_DIFFUSE = "101_DKA_WeatherStation_Diffuse_Horizontal_Radiation"
W_GTILT = "101_DKA_WeatherStation_Radiation_Global_Tilted"
W_TEMP = "101_DKA_WeatherStation_Weather_Temperature_Celsius"
W_RH = "101_DKA_WeatherStation_Weather_Relative_Humidity"
W_RAIN = "101_DKA_WeatherStation_Weather_Daily_Rainfall"
# Wind_Speed is dead (0% non-null) from 2017 on and Radiation_Global_Tilted has
# large gaps (56% in 2019); both are dropped so they don't wipe out whole years.
WEATHER_COLS = [W_GHI, W_DIFFUSE, W_TEMP, W_RH, W_RAIN]

# QC ceilings (kW). Per-channel and per-site physical caps.
CHANNEL_CAP_KW = 100.0
SITE_CAP_KW = 400.0
NIGHT_GHI = 5.0  # W/m2; below this, force power to 0

# Final hourly feature layout. Order matters: it defines the DKASC dataset
# profile indices (radiation first, target = site_AC_mean).
DKASC_COLUMNS = [
    "GHI_mean", "GHI_max", "GHI_min", "GHI_std",
    "Diffuse_mean",
    "Temp_mean", "Humidity_mean", "Rainfall_mean",
    "site_AC_mean", "site_AC_max", "site_AC_min", "site_AC_std",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]
TARGET_COL = "site_AC_mean"


def module_active_power_cols(header: list[str]) -> list[str]:
    """All per-module Active_Power channels, excluding MasterMeter."""
    return [
        c for c in header
        if c.endswith("_Active_Power")
        and re.search(r"_DKA_(M\d+)_", c)
        and "MasterMeter" not in c
    ]


def process_file(path: Path, ap_cols: list[str]) -> pd.DataFrame:
    """Read one yearly 5-min file -> QC'd 5-min site AC + weather."""
    usecols = ["timestamp"] + ap_cols + WEATHER_COLS
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp")

    # QC per Active_Power channel
    ap = df[ap_cols].apply(pd.to_numeric, errors="coerce")
    ap = ap.clip(lower=0.0, upper=CHANNEL_CAP_KW)
    site_ac = ap.sum(axis=1, min_count=1).clip(lower=0.0, upper=SITE_CAP_KW)

    weather = df[WEATHER_COLS].apply(pd.to_numeric, errors="coerce")

    # Night forcing via GHI
    ghi = weather[W_GHI]
    site_ac = site_ac.where(~(ghi < NIGHT_GHI), other=0.0)

    out = pd.DataFrame({"timestamp": df["timestamp"], "site_AC": site_ac})
    for c in WEATHER_COLS:
        out[c] = weather[c]
    return out


def to_hourly(five_min: pd.DataFrame) -> pd.DataFrame:
    g = five_min.set_index("timestamp")
    ac = g["site_AC"]
    hourly = pd.DataFrame({
        "GHI_mean": g[W_GHI].resample("1h").mean(),
        "GHI_max": g[W_GHI].resample("1h").max(),
        "GHI_min": g[W_GHI].resample("1h").min(),
        "GHI_std": g[W_GHI].resample("1h").std(),
        "Diffuse_mean": g[W_DIFFUSE].resample("1h").mean(),
        "Temp_mean": g[W_TEMP].resample("1h").mean(),
        "Humidity_mean": g[W_RH].resample("1h").mean(),
        "Rainfall_mean": g[W_RAIN].resample("1h").mean(),
        "site_AC_mean": ac.resample("1h").mean(),
        "site_AC_max": ac.resample("1h").max(),
        "site_AC_min": ac.resample("1h").min(),
        "site_AC_std": ac.resample("1h").std(),
    })
    return hourly


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df.index
    hour = ts.hour + ts.minute / 60.0
    month = ts.month
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()

    DKASC_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(RAW_DIR / "Alice_Springs_*.csv")))
    if not files:
        raise FileNotFoundError("no Alice_Springs_*.csv in dataset/")
    header = pd.read_csv(files[0], nrows=0).columns.tolist()
    ap_cols = module_active_power_cols(header)
    print(f"DKASC ingest: {len(files)} files, {len(ap_cols)} module Active_Power channels")

    parts = []
    for f in files:
        fp = Path(f)
        five = process_file(fp, ap_cols)
        hourly = to_hourly(five)
        print(f"  {fp.name}: 5min={len(five):,} -> hourly={len(hourly):,} "
              f"site_AC max={np.nanmax(hourly['site_AC_mean']):.1f} kW")
        parts.append(hourly)

    full = pd.concat(parts).sort_index()
    full = full[~full.index.duplicated(keep="first")]

    # Mark hours with no underlying data as synthetic, then interpolate short gaps
    is_syn = full["site_AC_mean"].isna().astype(int)
    full = full.interpolate(method="time", limit=3).ffill(limit=2).bfill(limit=2)
    full = add_time_features(full)
    full["is_synthetic"] = is_syn.reindex(full.index).fillna(1).astype(int)

    full = full[DKASC_COLUMNS + ["is_synthetic"]]
    n_before = len(full)
    full = full.dropna(axis=0)
    full = full.reset_index().rename(columns={"index": "timestamp", "timestamp": "timestamp"})

    full.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {OUT_PATH.name}: {len(full):,} hourly rows "
          f"({n_before - len(full):,} dropped as NaN)")
    print(f"  span: {full['timestamp'].min()} -> {full['timestamp'].max()}")
    print(f"  SCADA feature cols: {len(DKASC_COLUMNS)}  target='{TARGET_COL}' "
          f"(index {DKASC_COLUMNS.index(TARGET_COL)})")

    if args.diagnostics:
        print("\n=== diagnostics ===")
        ac = full["site_AC_mean"]
        print(f"site_AC_mean: min={ac.min():.2f} max={ac.max():.2f} "
              f"mean={ac.mean():.2f} p99={ac.quantile(0.99):.2f} kW")
        yr = full.assign(year=full["timestamp"].dt.year).groupby("year")["site_AC_mean"]
        print("per-year max / mean site AC (kW):")
        for y, grp in yr:
            print(f"  {y}: max={grp.max():7.1f}  mean={grp.mean():6.2f}  n={grp.size:,}")
        print(f"is_synthetic fraction: {full['is_synthetic'].mean()*100:.2f}%")
        # daily profile sanity
        hh = full.assign(h=full["timestamp"].dt.hour).groupby("h")["site_AC_mean"].mean()
        print("hourly mean profile (kW):")
        print("  " + " ".join(f"{h:02d}:{v:.0f}" for h, v in hh.items()))


if __name__ == "__main__":
    main()
