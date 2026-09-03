"""Build merged SCADA(DKASC) + GFS NWP datasets for the DKASC SAPRA experiment.

Mirrors code/legacy/build_merged_dataset.py but for the 16-column DKASC hourly
SCADA schema (main_dataset_dkasc.csv) and the Alice Springs GFS NWP file. NWP only
covers 2021+, so merged rows begin ~2021-03 (adapter-only; the backbone trains on
the full SCADA history separately).

For each SCADA row at timestamp T: 16 SCADA features at T, then NWP for
T+1..T+N_leads (13 vars/lead).

Usage:
    py code/build_merged_dkasc.py                 # build all tiers
    py code/build_merged_dkasc.py --tiers h24     # just H<=24
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import (
    DKASC_DATA_DIR as DATASET_DIR,
    NWP_VARS,
    NWP_VARS_PER_STEP,
    TIMESTAMP_COL,
    merged_nwp_column_names,
)

MAIN_DKASC_PATH = DATASET_DIR / "main_dataset_dkasc.csv"
NWP_DKASC_PATH = DATASET_DIR / "gfs_dkasc_forecast_hourly_20210101_20260115_full24h.csv"

DKASC_SCADA_COLS = 16  # main_dataset_dkasc feature columns (excl timestamp/is_synthetic)

TIERS = {
    "h24": (DATASET_DIR / "merged_dkasc.csv", 24, "leads_first"),
    "h168": (DATASET_DIR / "merged_dkasc_h168.csv", 168, "vars_first"),
    "h336": (DATASET_DIR / "merged_dkasc_h336.csv", 336, "vars_first"),
}


def load_scada() -> pd.DataFrame:
    df = pd.read_csv(MAIN_DKASC_PATH, parse_dates=[TIMESTAMP_COL])
    df = df.drop(columns=["is_synthetic"], errors="ignore")
    print(f"SCADA(DKASC): {len(df):,} rows x {len(df.columns)} cols "
          f"({df[TIMESTAMP_COL].min()} -> {df[TIMESTAMP_COL].max()})")
    return df


def load_nwp() -> pd.DataFrame:
    if not NWP_DKASC_PATH.exists():
        raise FileNotFoundError(f"missing NWP: {NWP_DKASC_PATH} (run download_nwp_dkasc.py)")
    df = pd.read_csv(NWP_DKASC_PATH, parse_dates=["time_local"])
    missing = [v for v in NWP_VARS if v not in df.columns]
    if missing:
        raise ValueError(f"missing NWP vars: {missing}")
    print(f"NWP(GFS):     {len(df):,} rows ({df['time_local'].min()} -> {df['time_local'].max()})")
    return df


def build_nwp_grid(nwp: pd.DataFrame):
    """NWP as a contiguous float32 grid + timestamp->row index."""
    arr = nwp[list(NWP_VARS)].to_numpy(dtype=np.float32)
    times = nwp["time_local"].to_numpy()
    pos = {t: i for i, t in enumerate(times)}
    return arr, times, pos


def build_merged(scada, nwp_grid, n_leads, storage_format) -> pd.DataFrame:
    scada_cols = [c for c in scada.columns if c != TIMESTAMP_COL]
    if len(scada_cols) != DKASC_SCADA_COLS:
        raise ValueError(f"expected {DKASC_SCADA_COLS} SCADA cols, got {len(scada_cols)}")

    nwp_arr, nwp_times, pos = nwp_grid
    M = len(nwp_times)
    scada_vals = scada[scada_cols].to_numpy(dtype=np.float32)
    origins = scada[TIMESTAMP_COL].to_numpy()
    one_h = np.timedelta64(1, "h")
    span = np.timedelta64(n_leads - 1, "h")

    # Pass 1: valid origins — NWP grid has n_leads contiguous hours from origin+1h.
    valid, starts = [], []
    for i, origin in enumerate(origins):
        r = pos.get(origin + one_h)
        if r is None or r + n_leads > M:
            continue
        if nwp_times[r + n_leads - 1] - nwp_times[r] != span:
            continue  # slice crosses a gap (e.g. 2021-Q1)
        valid.append(i)
        starts.append(r)

    n = len(valid)
    ncols = DKASC_SCADA_COLS + n_leads * NWP_VARS_PER_STEP
    matrix = np.empty((n, ncols), dtype=np.float32)
    keep_ts = origins[valid]
    for k, (i, r) in enumerate(zip(valid, starts)):
        block = nwp_arr[r:r + n_leads]          # [n_leads, 13]
        if storage_format == "leads_first":
            nwp_flat = block.reshape(-1)
        else:  # vars_first: [V0_L1..V0_Ln, V1_L1..]
            nwp_flat = block.T.reshape(-1)
        matrix[k, :DKASC_SCADA_COLS] = scada_vals[i]
        matrix[k, DKASC_SCADA_COLS:] = nwp_flat

    columns = list(scada_cols) + merged_nwp_column_names(n_leads, storage_format)
    result = pd.DataFrame(matrix, columns=columns)
    result.insert(0, TIMESTAMP_COL, keep_ts)
    result = result.replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    return result.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiers", nargs="+", choices=list(TIERS), default=list(TIERS))
    args = parser.parse_args()

    scada = load_scada()
    nwp = load_nwp()
    grid = build_nwp_grid(nwp)
    overlap = set(scada[TIMESTAMP_COL].to_numpy()) & set(grid[2])
    print(f"SCADA & NWP timestamp overlap: {len(overlap):,}")

    for tier in args.tiers:
        out_path, n_leads, storage = TIERS[tier]
        print(f"\nBuilding {out_path.name} ({n_leads} leads, {storage})...")
        merged = build_merged(scada, grid, n_leads, storage)
        merged.to_csv(out_path, index=False)
        exp_cols = 1 + DKASC_SCADA_COLS + n_leads * NWP_VARS_PER_STEP
        span = f"{merged[TIMESTAMP_COL].min()} -> {merged[TIMESTAMP_COL].max()}"
        print(f"  {len(merged):,} rows x {len(merged.columns)} cols "
              f"(expected {exp_cols}); {span}")


if __name__ == "__main__":
    main()
