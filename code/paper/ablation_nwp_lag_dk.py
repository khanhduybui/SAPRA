"""NWP release-lag sensitivity ablation for SAPRA (DKASC / Alice Springs).

Motivation
----------
The merged NWP used for the main results is *retrospective* (Open-Meteo
historical-forecast-api stitches the shortest available lead, i.e. near-analysis
quality). That makes the reported gains an *upper bound* on operational skill:
at forecast time t you would only have a genuine multi-day-ahead forecast, which
is noisier. This script quantifies how much of SAPRA's gain survives when the NWP
is progressively *staler*.

Method
------
Open-Meteo's Previous-Runs archive exposes `{var}_previous_day{N}` — the value for
each target hour as it was forecast N days earlier (N=1..7, back to 2021). For a
uniform lag Delta we replace the entire NWP block feeding the adapter with the
`previous_day{Delta}` forecast for each target hour, then RE-EVALUATE the already
trained frozen adapter (no retraining). Delta=0 keeps the current pipeline NWP =
the reported number. As Delta grows the NWP degrades from ~analysis to a 7-day-old
forecast, bracketing where the true operational skill lies.

y_base is independent of Delta (the backbone reads only SCADA columns), so it is
precomputed once; only the adapter's NWP-reading path changes across lags.

Usage
-----
    py code/dkasc/ablation_nwp_lag.py --backbone LSTM --horizon 48
    py code/dkasc/ablation_nwp_lag.py --backbone LSTM --horizon 48 --lags 1 3 5 7
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import DataLoader

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
import _common  # noqa: F401  (puts code/ and code/dkasc/ on sys.path)

from adapter.spara import SapraAdapter, SapraConfig
from backbones import build_backbone
from utils import DEFAULT_NIGHT_RULE, night_masks_for_windows
from schema import (
    DKASC_CKPT_DIR as CHECKPOINT_DIR,
    DKASC_DATA_DIR as DATASET_DIR,
    NWP_VARS,
    NWP_VARS_PER_STEP,
)
from utils import freeze_module, resolve_device, seed_everything

# Reuse the exact DKASC pipeline pieces so the ablation matches training 1:1.
from train_dkasc import (
    ADAPTER_TEST_YEARS,
    ADAPTER_PARAMS,
    BACKBONE_PARAMS,
    HOUR_COS_IDX,
    HOUR_SIN_IDX,
    MONTH_COS_IDX,
    MONTH_SIN_IDX,
    REGIME_RAD_INDICES,
    SCADA_COLS,
    SITE_UTC_OFFSET_HOURS,
    TARGET_INDEX,
    WinDS,
    contiguous_starts,
    default_lookback,
    evaluate,
    load_merged,
    precompute,
)

LAT, LON, TZ = -23.762, 133.874, "Australia/Darwin"
PREVRUN_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PREVRUN_DIR = DATASET_DIR / "prevrun"
ONE_H = np.timedelta64(1, "h")


# --------------------------------------------------------------- previous-runs
def _fetch_prevrun(lag: int, start: str, end: str) -> pd.DataFrame:
    """Fetch all NWP vars at `previous_day{lag}` over [start, end] (chunked)."""
    hourly = ",".join(f"{v}_previous_day{lag}" for v in NWP_VARS)
    frames, cur = [], datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    while cur <= end_dt:
        chunk_end = min(cur + timedelta(days=180), end_dt)
        params = dict(latitude=LAT, longitude=LON,
                      start_date=cur.strftime("%Y-%m-%d"),
                      end_date=chunk_end.strftime("%Y-%m-%d"),
                      hourly=hourly, timezone=TZ, models="gfs_global",
                      wind_speed_unit="ms")
        for attempt in range(5):
            try:
                r = requests.get(PREVRUN_API, params=params, timeout=120)
                r.raise_for_status()
                j = r.json()
                if j.get("error"):
                    raise RuntimeError(j.get("reason", "api error"))
                break
            except (requests.RequestException, RuntimeError) as exc:
                print(f"    retry {attempt + 1}/5: {exc}")
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        h = pd.DataFrame(j["hourly"])
        h = h.rename(columns={"time": "time_local",
                              **{f"{v}_previous_day{lag}": v for v in NWP_VARS}})
        frames.append(h)
        cur = chunk_end + timedelta(days=1)
        time.sleep(1)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("time_local")
    df["time_local"] = pd.to_datetime(df["time_local"])
    return df.sort_values("time_local").reset_index(drop=True)


def get_prevrun_grid(lag: int, start: str, end: str):
    """Cached previous_day{lag} NWP -> (arr[M,13] float32, pos: ts->row)."""
    PREVRUN_DIR.mkdir(parents=True, exist_ok=True)
    path = PREVRUN_DIR / f"gfs_dkasc_prevday{lag}.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["time_local"])
    else:
        print(f"  fetching previous_day{lag} NWP {start}->{end} ...")
        df = _fetch_prevrun(lag, start, end)
        df.to_csv(path, index=False)
        print(f"    saved {path.name}: {len(df):,} rows")
    df["rain"] = df["rain"].fillna(0.0)  # rain sparsely populated, same as base
    # The Previous-Runs GFS archive does not expose the split cloud layers
    # (cloud_cover_low/mid/high are entirely null); only the aggregate
    # cloud_cover is available. Fill the three split channels from the aggregate
    # of the SAME lagged run so all cloud info stays at the same staleness (no
    # fresh-data leakage into the ablation).
    for layer in ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"):
        if layer in df.columns:
            df[layer] = df[layer].fillna(df["cloud_cover"])
    arr = df[list(NWP_VARS)].to_numpy(dtype=np.float32)
    times = df["time_local"].to_numpy()
    pos = {t: i for i, t in enumerate(times)}
    return arr, pos


def build_lag_nwp(m_v: np.ndarray, m_ts: np.ndarray, horizon: int,
                  grid, valid_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (m_v_lag, valid_row): copy of m_v with the NWP block of EVERY row
    replaced by the lagged forecast for that row's own target hours T+1..T+H,
    lead-major [H, V] to match load_merged / adapter._extract_nwp. A row is
    invalid if any of its H target hours is missing from the lag grid."""
    arr, pos = grid
    n_rows = m_v.shape[0]
    # valid_only skips the full copy: the caller needs every lag's coverage mask
    # before it can fix the window set, but only one lagged array at a time.
    m_v_lag = None if valid_only else m_v.copy()
    valid = np.zeros(n_rows, dtype=bool)
    block = np.empty((horizon, NWP_VARS_PER_STEP), dtype=np.float32)
    for i in range(n_rows):
        T = m_ts[i]
        ok = True
        for k in range(horizon):
            r = pos.get(T + np.timedelta64(k + 1, "h"))
            if r is None:
                ok = False
                break
            block[k] = arr[r]
        if not ok or not np.isfinite(block).all():
            continue
        valid[i] = True
        if m_v_lag is not None:
            m_v_lag[i, SCADA_COLS:] = block.reshape(-1)  # lead-major
    return m_v_lag, valid


# ------------------------------------------------------------------- main flow
def load_frozen(name, horizon, lookback, device):
    bb = build_backbone(name=name, lookback=lookback, horizon=horizon,
                        input_dim=SCADA_COLS, target_indices=(TARGET_INDEX,),
                        **BACKBONE_PARAMS).to(device)
    bb_path = CHECKPOINT_DIR / "DKASC_backbone" / f"{name}_{lookback}_{horizon}.pt"
    if not bb_path.exists():
        raise FileNotFoundError(f"missing backbone ckpt: {bb_path} (train first)")
    bb.load_state_dict(torch.load(bb_path, map_location=device, weights_only=True))
    freeze_module(bb)

    ad_path = (CHECKPOINT_DIR / "SAPRA_DKASC" /
               f"SAPRA_DKASC_{name}_{lookback}_{horizon}_adapter.pt")
    if not ad_path.exists():
        raise FileNotFoundError(f"missing adapter ckpt: {ad_path} (train first)")
    return bb, ad_path


def build_adapter(horizon, peak, ad_path, device):
    adapter = SapraAdapter(SapraConfig(
        horizon=horizon, target_dim=1,
        input_dim=SCADA_COLS + horizon * NWP_VARS_PER_STEP,
        nwp_start_col=SCADA_COLS, nwp_vars_per_step=NWP_VARS_PER_STEP,
        nwp_lead_times=horizon, scada_cols=SCADA_COLS, ac_power_index=TARGET_INDEX,
        regime_radiation_indices=REGIME_RAD_INDICES,
        hour_sin_index=HOUR_SIN_IDX, hour_cos_index=HOUR_COS_IDX,
        month_sin_index=MONTH_SIN_IDX, month_cos_index=MONTH_COS_IDX,
        peak_capacity=peak, **ADAPTER_PARAMS)).to(device)
    adapter.load_state_dict(torch.load(ad_path, map_location=device, weights_only=True))
    adapter.eval()
    return adapter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="LSTM")
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--lookback", type=int, default=None)
    ap.add_argument("--lags", type=int, nargs="+", default=[1, 3, 5, 7])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = resolve_device()
    seed_everything(args.seed, deterministic=True)
    name = args.backbone
    H = args.horizon
    L = args.lookback or default_lookback(H)
    print(f"NWP-lag ablation: {name} L={L} H={H} lags={args.lags}  device={device}")

    # ---- data + frozen models ----
    m_v, m_ts = load_merged(H)
    starts0 = contiguous_starts(m_ts, L, H, ADAPTER_TEST_YEARS)
    if len(starts0) == 0:
        raise RuntimeError("no test windows")
    peak = float(np.nanmax(m_v[:, TARGET_INDEX]))
    bb, ad_path = load_frozen(name, H, L, device)

    # ---- lag grids + per-row validity (origin row = start + L - 1) ----
    fetch_start = "2023-12-01"
    fetch_end = (pd.to_datetime(m_ts.max()) + pd.Timedelta(hours=H + 1)).strftime("%Y-%m-%d")
    valid_all = np.ones(m_v.shape[0], dtype=bool)
    for d in args.lags:
        grid = get_prevrun_grid(d, fetch_start, fetch_end)
        _, valid = build_lag_nwp(m_v, m_ts, H, grid, valid_only=True)
        valid_all &= valid

    origin_rows = starts0 + L - 1
    keep = valid_all[origin_rows]
    starts = starts0[keep]
    print(f"test windows: {len(starts0):,} -> {len(starts):,} with full lag coverage")

    # ---- y_base once (backbone reads only SCADA -> lag-invariant) ----
    yb = precompute(bb, m_v, starts, L, H, device)
    bb.to("cpu"); del bb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    adapter = build_adapter(H, peak, ad_path, device)

    night = night_masks_for_windows(
        DEFAULT_NIGHT_RULE, m_ts, starts, L, H, LAT, LON, SITE_UTC_OFFSET_HOURS
    )

    def eval_on(values):
        dl = DataLoader(WinDS(values, starts, L, H, yb, night),
                        batch_size=64, shuffle=False)
        return evaluate(adapter, dl, device)

    def gains(m):
        # referenced to Backbone+Physics, matching the main result tables
        g = (m["mae_base_phys"] - m["mae"]) / max(m["mae_base_phys"], 1e-9) * 100
        pg = (m["peak_mae_base_phys"] - m["peak_mae"]) / max(m["peak_mae_base_phys"], 1e-9) * 100
        return g, pg

    # ---- Delta=0 baseline (current pipeline NWP) ----
    rows = []
    m0 = eval_on(m_v)
    g0, pg0 = gains(m0)
    rows.append({"lag": 0, "mae": m0["mae"], "mae_base": m0["mae_base"],
                 "mae_base_phys": m0["mae_base_phys"],
                 "gain": g0, "peak_gain": pg0, "r2": m0["r2"]})
    print(f"  Delta=0 (pipeline)  Base={m0['mae_base']:.3f} SAPRA={m0['mae']:.3f}  "
          f"Gain={g0:+.1f}%  Peak={pg0:+.1f}%  R2={m0['r2']:.4f}")

    for d in args.lags:
        m_v_lag, _ = build_lag_nwp(m_v, m_ts, H, get_prevrun_grid(d, fetch_start, fetch_end))
        m = eval_on(m_v_lag)
        del m_v_lag
        gc.collect()
        g, pg = gains(m)
        rows.append({"lag": d, "mae": m["mae"], "mae_base": m["mae_base"],
                     "mae_base_phys": m["mae_base_phys"],
                     "gain": g, "peak_gain": pg, "r2": m["r2"]})
        print(f"  Delta={d}d          Base={m['mae_base']:.3f} SAPRA={m['mae']:.3f}  "
              f"Gain={g:+.1f}%  Peak={pg:+.1f}%  R2={m['r2']:.4f}")

    out = {"backbone": name, "L": L, "H": H, "peak": peak,
           "n_windows": int(len(starts)), "rows": rows}
    out_path = CHECKPOINT_DIR / "SAPRA_DKASC" / f"ablation_nwplag_{name}_{L}_{H}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {out_path.name}")

    # LaTeX rows for sec:nwplag
    print("\n% --- LaTeX (Delta, Base MAE, SAPRA MAE, Gain, Peak Gain, R2) ---")
    for r in rows:
        lab = "0 (pipeline)" if r["lag"] == 0 else f"{r['lag']}"
        print(f"{lab} & {r['mae_base']:.1f} & {r['mae']:.1f} & "
              f"{r['gain']:+.1f}\\% & {r['peak_gain']:+.1f}\\% & {r['r2']:.3f} \\\\")


if __name__ == "__main__":
    main()
