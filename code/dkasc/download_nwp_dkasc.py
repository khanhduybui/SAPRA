"""Download GFS forecasts for DKASC / Alice Springs from Open-Meteo.

Unlike the Trung Nam pipeline (which used the ERA5 archive endpoint), DKASC uses
the Historical Forecast API, which archives actual past GFS forecasts. That API
only has data from ~2021 onward, which is why the SAPRA adapter for DKASC trains
on 2021-2022 (backbone can still train on 2015-2022 SCADA, which needs no NWP).

Range default 2021-01-01 -> 2026-01-15: covers adapter train (2021-2022),
val (2023), test (2024-2025) plus horizon tails past 2025-12-31.

Usage:
    py code/download_nwp_dkasc.py
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import DKASC_DATA_DIR as DATASET_DIR, NWP_VARS

LAT = -23.762
LON = 133.874
TZ = "Australia/Darwin"
API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OUT_PATH = DATASET_DIR / "gfs_dkasc_forecast_hourly_20210101_20260115_full24h.csv"


def build_params(start_date: str, end_date: str) -> dict:
    return {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(NWP_VARS),
        "timezone": TZ,
        "wind_speed_unit": "ms",
        "models": "gfs_global",
    }


def fetch(params: dict) -> dict:
    for attempt in range(5):
        try:
            r = requests.get(API_URL, params=params, timeout=120)
            r.raise_for_status()
            j = r.json()
            if j.get("error"):
                raise RuntimeError(j.get("reason", "unknown API error"))
            return j
        except (requests.RequestException, RuntimeError) as exc:
            print(f"  Retry {attempt + 1}/5: {exc}")
            if attempt < 4:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("failed after 5 attempts")


def parse(data: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["hourly"]).rename(columns={"time": "time_local"})
    df["time_local"] = pd.to_datetime(df["time_local"])
    return df


def download_range(start: datetime, end: datetime) -> pd.DataFrame:
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=180), end)
        s, e = cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        print(f"  Fetching {s} -> {e}...")
        chunk = parse(fetch(build_params(s, e)))
        print(f"    {len(chunk):,} rows")
        chunks.append(chunk)
        cur = chunk_end + timedelta(days=1)
        time.sleep(1)
    df = pd.concat(chunks, ignore_index=True).drop_duplicates("time_local")
    return df.sort_values("time_local").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-01-15")
    args = parser.parse_args()

    print(f"DKASC NWP (GFS) download: {args.start} -> {args.end}")
    print(f"  Location: {LAT}, {LON} ({TZ})   Vars: {len(NWP_VARS)}")

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    df = download_range(start, end)

    missing = [v for v in NWP_VARS if v not in df.columns]
    if missing:
        raise ValueError(f"missing NWP vars: {missing}")
    # GFS 'rain' is sparsely populated (~44% null); 'precipitation' covers the
    # same signal and is the variable the adapter actually reads, so fill rain=0.
    df["rain"] = df["rain"].fillna(0.0)
    # Remaining core-var gaps are the pre-2021-03-24 block (GFS archive start);
    # they drop out naturally at merge (adapter still trains on 2021-04..2022).
    n_null = int(df[list(NWP_VARS)].isnull().any(axis=1).sum())
    ghi = df["shortwave_radiation"]

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved: {OUT_PATH.name}")
    print(f"  {len(df):,} rows, {df['time_local'].min()} -> {df['time_local'].max()}")
    print(f"  rows with any NaN NWP var: {n_null:,}")
    print(f"  GHI mean={ghi.mean():.0f} max={ghi.max():.0f} W/m2")


if __name__ == "__main__":
    main()
