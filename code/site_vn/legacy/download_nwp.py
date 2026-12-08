"""Download GFS forecasts from the Open-Meteo Historical Forecast API.

The SAPRA merge uses the full 24h file so non-radiation weather variables stay
physically meaningful overnight. A daytime-only CSV is also saved as a compact
diagnostic/legacy artifact.

Usage:
    py code/download_nwp.py
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta

import pandas as pd
import requests

from schema import DATASET_DIR, NWP_DAYTIME_PATH, NWP_FULL24H_PATH, NWP_VARS


LAT = 11.64
LON = 108.94
TZ = "Asia/Bangkok"
API_URL = "https://archive-api.open-meteo.com/v1/archive"


def build_url(start_date: str, end_date: str) -> str:
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(NWP_VARS),
        "timezone": TZ,
        "wind_speed_unit": "ms",
        "models": "gfs_global",
    }
    return API_URL + "?" + "&".join(f"{key}={value}" for key, value in params.items())


def fetch(url: str) -> dict:
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            print(f"  Retry {attempt + 1}/5: {exc}")
            if attempt < 4:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("failed after 5 attempts")


def parse(data: dict) -> pd.DataFrame:
    hourly = data["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "time_local"})
    df["time_local"] = pd.to_datetime(df["time_local"])
    return df


def download_range(start: datetime, end: datetime) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=180), end)
        start_s = chunk_start.strftime("%Y-%m-%d")
        end_s = chunk_end.strftime("%Y-%m-%d")
        print(f"  Fetching {start_s} -> {end_s}...")
        chunk = parse(fetch(build_url(start_s, end_s)))
        chunks.append(chunk)
        print(f"    {len(chunk):,} rows")
        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(1)

    df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(subset=["time_local"]).sort_values("time_local")
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-02-28")
    parser.add_argument(
        "--day-start",
        type=int,
        default=5,
        help="First daytime hour (local, inclusive)",
    )
    parser.add_argument(
        "--day-end",
        type=int,
        default=19,
        help="Last daytime hour (local, exclusive)",
    )
    args = parser.parse_args()

    print(f"SAPRA NWP Download: {args.start} -> {args.end}")
    print(f"  Location: {LAT}, {LON}")
    print(f"  Vars:     {len(NWP_VARS)}")

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    df = download_range(start, end)

    day_mask = (df["time_local"].dt.hour >= args.day_start) & (
        df["time_local"].dt.hour < args.day_end
    )
    df_day = df[day_mask].copy()

    n_days_full = len(df["time_local"].dt.date.unique())
    n_days_day = len(df_day["time_local"].dt.date.unique())
    ghi_day = df_day["shortwave_radiation"]
    ghi_night = df.loc[~day_mask, "shortwave_radiation"]

    print(f"\n  Full:  {len(df):,} rows ({len(df) / n_days_full:.1f} h/day)")
    print(f"  Day:   {len(df_day):,} rows ({len(df_day) / n_days_day:.1f} h/day)")
    print(f"  Day GHI:   mean={ghi_day.mean():.0f}, max={ghi_day.max():.0f} W/m2")
    print(f"  Night GHI: mean={ghi_night.mean():.1f}, max={ghi_night.max():.1f} W/m2")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(NWP_FULL24H_PATH, index=False)
    df_day.to_csv(NWP_DAYTIME_PATH, index=False)
    print(f"\nSaved training NWP: {NWP_FULL24H_PATH}")
    print(f"Saved daytime NWP:  {NWP_DAYTIME_PATH}")


if __name__ == "__main__":
    main()
