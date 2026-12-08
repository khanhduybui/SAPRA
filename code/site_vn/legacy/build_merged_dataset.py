"""Build merged SCADA + full-24h NWP datasets for SAPRA training.

For each SCADA row at timestamp T, the merged row contains:
  - 29 SCADA features at T
  - NWP forecasts for T+1, T+2, ..., T+N_LEADS, with 13 variables per lead

The merge uses the full 24h Open-Meteo GFS file. Radiation is naturally zero
or near-zero at night, while temperature, humidity, wind, cloud, precipitation,
and rain remain physically meaningful instead of being zero-filled.

Storage format:
  - merged_scada_nwp.csv:      leads-first, for H <= 24
  - merged_scada_nwp_h168.csv: vars-first, for H <= 168
  - merged_scada_nwp_h336.csv: vars-first, for H <= 336

Usage:
    py code/build_merged_dataset.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from schema import (
    DATASET_DIR,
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
    TIMESTAMP_COL,
    merged_nwp_column_names,
)


VARIANTS = (
    (MERGED_H24_PATH, NWP_LEADS_H24, "leads_first"),
    (MERGED_H168_PATH, NWP_LEADS_H168, "vars_first"),
    (MERGED_H336_PATH, NWP_LEADS_H336, "vars_first"),
)


def load_scada() -> pd.DataFrame:
    df = pd.read_csv(MAIN_DATASET_PATH, parse_dates=[TIMESTAMP_COL])
    df = df.drop(columns=[SYNTHETIC_COL], errors="ignore")
    print(f"SCADA: {len(df):,} rows x {len(df.columns)} cols")
    print(f"  Time: {df[TIMESTAMP_COL].min()} -> {df[TIMESTAMP_COL].max()}")
    return df


def load_nwp() -> pd.DataFrame:
    if not NWP_FULL24H_PATH.exists():
        raise FileNotFoundError(
            f"NWP not found: {NWP_FULL24H_PATH}\n"
            "Run: py code/download_nwp.py"
        )
    df = pd.read_csv(NWP_FULL24H_PATH, parse_dates=["time_local"])
    missing = [name for name in NWP_VARS if name not in df.columns]
    if missing:
        raise ValueError(f"missing NWP variables: {missing}")
    print(f"NWP:   {len(df):,} rows x {len(df.columns)} cols (full 24h)")
    print(f"  Time: {df['time_local'].min()} -> {df['time_local'].max()}")
    return df


def build_nwp_lookup(nwp: pd.DataFrame) -> dict[pd.Timestamp, np.ndarray]:
    return {
        row["time_local"]: np.array([row[var] for var in NWP_VARS], dtype=np.float32)
        for _, row in nwp.iterrows()
    }


def get_nwp_at(t: pd.Timestamp, lookup: dict[pd.Timestamp, np.ndarray]) -> np.ndarray:
    # Only the tail near the downloaded range can be missing.
    return lookup.get(t, np.zeros(NWP_VARS_PER_STEP, dtype=np.float32))


def build_merged(
    scada: pd.DataFrame,
    nwp_lookup: dict[pd.Timestamp, np.ndarray],
    n_leads: int,
    storage_format: str,
) -> pd.DataFrame:
    scada_cols = [col for col in scada.columns if col != TIMESTAMP_COL]
    timestamps: list[pd.Timestamp] = []
    rows: list[np.ndarray] = []

    for _, scada_row in scada.iterrows():
        origin = scada_row[TIMESTAMP_COL]
        future = [
            get_nwp_at(origin + pd.Timedelta(hours=lead), nwp_lookup)
            for lead in range(1, n_leads + 1)
        ]

        scada_values = scada_row[scada_cols].to_numpy(dtype=np.float32)
        if storage_format == "leads_first":
            nwp_values = np.concatenate(future)
        elif storage_format == "vars_first":
            nwp_values = np.stack(future, axis=0).T.reshape(-1)
        else:
            raise ValueError(f"unknown storage format: {storage_format}")

        timestamps.append(origin)
        rows.append(np.concatenate([scada_values, nwp_values]))

    columns = list(scada_cols)
    columns.extend(merged_nwp_column_names(n_leads, storage_format))
    result = pd.DataFrame(rows, columns=columns)
    result.insert(0, TIMESTAMP_COL, timestamps)
    result = result.replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    return result.reset_index(drop=True)


def validate_dataset(
    df: pd.DataFrame,
    n_leads: int,
    storage_format: str,
    name: str,
) -> None:
    expected_cols = 1 + SCADA_COLS + n_leads * NWP_VARS_PER_STEP
    if len(df.columns) != expected_cols:
        raise ValueError(f"{name}: expected {expected_cols} cols, got {len(df.columns)}")
    if df.isnull().any().any():
        raise ValueError(f"{name}: contains NaN")

    nwp_start = 1 + SCADA_COLS
    ghi_lead1 = float(df.iloc[0, nwp_start])
    print(
        f"  {name}: {len(df):,} rows x {len(df.columns)} cols, "
        f"{storage_format}, GHI[lead1]={ghi_lead1:.1f} W/m2"
    )


def main() -> None:
    print("=" * 65)
    print("SAPRA: Build Merged SCADA + NWP Datasets")
    print("=" * 65)

    scada = load_scada()
    nwp = load_nwp()
    nwp_lookup = build_nwp_lookup(nwp)

    print(f"NWP lookup: {len(nwp_lookup):,} timestamps (full 24h)")
    overlap = set(scada[TIMESTAMP_COL]) & set(nwp_lookup.keys())
    print(f"SCADA & NWP overlap: {len(overlap):,} timestamps")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for out_path, n_leads, storage_format in VARIANTS:
        print(f"\nBuilding {out_path.name} ({n_leads} leads, {storage_format})...")
        merged = build_merged(scada, nwp_lookup, n_leads, storage_format)
        merged.to_csv(out_path, index=False)
        validate_dataset(merged, n_leads, storage_format, out_path.name)

    print("\nAll datasets built successfully.")


if __name__ == "__main__":
    main()
