"""NWP release-lag sensitivity ablation for SAPRA on Trung Nam.

Mirror of code/dkasc/ablation_nwp_lag.py but for the Trung Nam pipeline
(29 SCADA cols, target_dim=2, vars-first merged storage, year_split_starts).
Answers the reviewer's point-in-time concern for the Trung Nam site: it replaces
the retrospective NWP feeding the (frozen, retrained) adapter with genuine
lead-controlled forecasts (Open-Meteo Previous-Runs pd1..pd7) and re-evaluates,
quantifying how much of the reported gain survives realistically stale NWP.

Usage:
    py code/trungnam/ablation_nwp_lag_tn.py --backbone LSTM --horizon 48
    py code/trungnam/ablation_nwp_lag_tn.py --backbone LSTM --horizon 168 --lags 1 3 5 7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
import _common  # noqa: F401  (puts code/ on sys.path)

from adapter.spara import SapraAdapter, SapraConfig
from backbones import build_backbone
from schema import (
    TRUNGNAM_CKPT_DIR as CHECKPOINT_DIR,
    TRUNGNAM_DATA_DIR,
    HOUR_COS_INDEX, HOUR_SIN_INDEX,
    MERGED_H168_PATH, MERGED_H336_PATH,
    NWP_LEADS_H168, NWP_LEADS_H336,
    NWP_START, NWP_VARS, NWP_VARS_PER_STEP, SCADA_COLS,
    drop_auxiliary_columns, year_split_starts,
    target_indices as resolve_target_indices,
    vars_first_nwp_to_lead_major,
)
from utils import (DEFAULT_NIGHT_RULE, comparison_metrics, freeze_module,
                   night_masks_for_windows, resolve_device)

LAT, LON, TZ = 11.64, 108.94, "Asia/Bangkok"
UTC_OFFSET_HOURS = 7.0
PREVRUN_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
PREVRUN_DIR = TRUNGNAM_DATA_DIR / "prevrun"


def _fetch_prevrun(lag, start, end):
    hourly = ",".join(f"{v}_previous_day{lag}" for v in NWP_VARS)
    frames, cur = [], datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    while cur <= end_dt:
        ce = min(cur + timedelta(days=180), end_dt)
        p = dict(latitude=LAT, longitude=LON, start_date=cur.strftime("%Y-%m-%d"),
                 end_date=ce.strftime("%Y-%m-%d"), hourly=hourly, timezone=TZ,
                 models="gfs_global", wind_speed_unit="ms")
        for att in range(5):
            try:
                r = requests.get(PREVRUN_API, params=p, timeout=120); r.raise_for_status()
                j = r.json()
                if j.get("error"):
                    raise RuntimeError(j.get("reason", "api error"))
                break
            except (requests.RequestException, RuntimeError) as exc:
                print(f"    retry {att+1}/5: {exc}")
                if att == 4:
                    raise
                time.sleep(5 * (att + 1))
        h = pd.DataFrame(j["hourly"]).rename(columns={"time": "time_local",
                        **{f"{v}_previous_day{lag}": v for v in NWP_VARS}})
        frames.append(h); cur = ce + timedelta(days=1); time.sleep(1)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("time_local")
    df["time_local"] = pd.to_datetime(df["time_local"])
    return df.sort_values("time_local").reset_index(drop=True)


def get_prevrun_grid(lag, start, end):
    PREVRUN_DIR.mkdir(parents=True, exist_ok=True)
    path = PREVRUN_DIR / f"gfs_tn_prevday{lag}.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["time_local"])
    else:
        print(f"  fetching previous_day{lag} NWP {start}->{end} ...")
        df = _fetch_prevrun(lag, start, end); df.to_csv(path, index=False)
        print(f"    saved {path.name}: {len(df):,} rows")
    df["rain"] = df["rain"].fillna(0.0)
    for layer in ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"):
        if layer in df.columns:
            df[layer] = df[layer].fillna(df["cloud_cover"])
    arr = df[list(NWP_VARS)].to_numpy(dtype=np.float32)
    pos = {t: i for i, t in enumerate(df["time_local"].to_numpy())}
    return arr, pos


def build_lag_nwp(m_v, m_ts, horizon, grid):
    """Overwrite every row's NWP block with the lagged forecast for its own
    target hours T+1..T+H, lead-major (matches adapter._extract_nwp)."""
    arr, pos = grid
    out = m_v.copy()
    valid = np.zeros(len(m_v), dtype=bool)
    block = np.empty((horizon, NWP_VARS_PER_STEP), dtype=np.float32)
    for i in range(len(m_v)):
        T = m_ts[i]; ok = True
        for k in range(horizon):
            r = pos.get(T + np.timedelta64(k + 1, "h"))
            if r is None:
                ok = False; break
            block[k] = arr[r]
        if not ok or not np.isfinite(block).all():
            continue
        valid[i] = True
        out[i, NWP_START:] = block.reshape(-1)
    return out, valid


def load_tn(horizon):
    path, leads = (MERGED_H168_PATH, NWP_LEADS_H168) if horizon <= 168 else (MERGED_H336_PATH, NWP_LEADS_H336)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    ts_full = df["timestamp"]
    feat = drop_auxiliary_columns(df).replace([np.inf, -np.inf], np.nan)
    keep = feat.notna().all(axis=1)
    feat = feat[keep].reset_index(drop=True)
    ts = ts_full[keep].reset_index(drop=True).to_numpy()
    cols = list(feat.columns); tgt = resolve_target_indices(cols, context=path.name)
    vals = vars_first_nwp_to_lead_major(feat.to_numpy(np.float32), horizon, leads)
    return vals, ts, tgt


@torch.no_grad()
def evaluate(adapter, m_v, starts, L, H, yb, tgt, device, night_masks):
    Y, P, B, N = [], [], [], []
    for i in range(0, len(starts), 16):
        s = starts[i:i + 16]
        x = torch.from_numpy(np.stack([m_v[j:j + L] for j in s])).to(device)
        y = torch.from_numpy(np.stack([m_v[j + L:j + L + H][:, tgt] for j in s])).to(device)
        nm = night_masks[i:i + 16].to(device)
        out = adapter(x, yb[i:i + 16].to(device), nm)
        Y.append(y[:, :, 0].cpu()); P.append(out.y_pred[:, :, 0].cpu()); B.append(yb[i:i+16, :, 0])
        N.append(nm[:, :, 0].bool().cpu())
    y = torch.cat(Y); p = torch.cat(P); b = torch.cat(B); night = torch.cat(N)
    # shared helper so the lag rows use the same metric definitions, and the same
    # Backbone+Physics reference, as the main result tables
    return comparison_metrics(y, p, b, night)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="LSTM")
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--lookback", type=int, default=72)
    ap.add_argument("--lags", type=int, nargs="+", default=[1, 3, 5, 7])
    args = ap.parse_args()
    device = resolve_device()
    name, H, L = args.backbone, args.horizon, args.lookback
    print(f"TN NWP-lag ablation: {name} L={L} H={H} lags={args.lags}  device={device}")

    m_v, m_ts, tgt = load_tn(H)
    _, _, starts0 = year_split_starts(len(m_v), L, H)
    starts0 = starts0[starts0 + L + H <= len(m_v)]

    # frozen backbone -> y_base (lag-invariant); adapter (retrained)
    bb = build_backbone(name=name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=tgt).to(device)
    bb.load_state_dict(torch.load(CHECKPOINT_DIR / f"{name}_Hybrid/{name}_Hybrid_{L}_{H}_backbone_best.pt",
                                  map_location=device, weights_only=True))
    bb.eval(); freeze_module(bb)
    sd = torch.load(CHECKPOINT_DIR / f"SAPRA/SAPRA_{name}_{L}_{H}_adapter_best.pt",
                    map_location=device, weights_only=True)
    rh = sd["regime_net.0.weight"].shape[0]; nh = sd["nano_net.0.weight"].shape[0]
    dh = sd["daily_encoder.0.weight"].shape[0] if "daily_encoder.0.weight" in sd else 0
    peak = float(np.nanmax(m_v[:, tgt[0]]))
    cfg = SapraConfig(horizon=H, target_dim=2, input_dim=NWP_START + H * NWP_VARS_PER_STEP,
                      nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP,
                      nwp_lead_times=H, hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                      residual_scale=1.0, gate_bias_keep=0.3, daily_hidden=dh, nano_hidden=nh,
                      regime_hidden=rh, dropout=0.1, peak_capacity=peak)
    ad = SapraAdapter(cfg).to(device); ad.load_state_dict(sd); ad.eval()

    # lag grids + common valid window set
    fetch_start = "2025-12-01"
    fetch_end = (pd.to_datetime(m_ts.max()) + pd.Timedelta(hours=H + 1)).strftime("%Y-%m-%d")
    lag_v = {}; valid_all = np.ones(len(m_v), dtype=bool)
    for d in args.lags:
        g = get_prevrun_grid(d, fetch_start, fetch_end)
        mv, val = build_lag_nwp(m_v, m_ts, H, g); lag_v[d] = mv; valid_all &= val
    starts = starts0[valid_all[starts0 + L - 1]]
    print(f"test windows: {len(starts0):,} -> {len(starts):,} with full lag coverage")

    yb = []
    with torch.no_grad():
        for i in range(0, len(starts), 16):
            s = starts[i:i + 16]
            x = torch.from_numpy(np.stack([m_v[j:j + L] for j in s])).to(device)
            yb.append(bb(x[:, :, :SCADA_COLS]).cpu())
    yb = torch.cat(yb)
    night_masks = torch.from_numpy(
        night_masks_for_windows(
            DEFAULT_NIGHT_RULE, m_ts, starts, L, H, LAT, LON, UTC_OFFSET_HOURS
        )
    )

    def pct(ref, val):
        return (ref - val) / max(ref, 1e-9) * 100

    rows = []
    for lab, mv in [("0 (pipeline)", m_v)] + [(str(d), lag_v[d]) for d in args.lags]:
        m = evaluate(ad, mv, starts, L, H, yb, tgt, device, night_masks)
        d_phys = pct(m["mae_base_phys"], m["mae"])
        pd_phys = pct(m["peak_mae_base_phys"], m["peak_mae"])
        rows.append((lab, m["mae_base"] / 1000, m["mae_base_phys"] / 1000,
                     m["mae"] / 1000, d_phys, pd_phys, m["r2"]))
        print(f"  d={lab:<12} Raw={m['mae_base']/1000:.1f} +Phys={m['mae_base_phys']/1000:.1f} "
              f"SAPRA={m['mae']/1000:.1f} kW  dPhys={d_phys:+.1f}%  Peak={pd_phys:+.1f}%  "
              f"R2={m['r2']:.4f}")

    out = CHECKPOINT_DIR / "SAPRA" / f"ablation_nwplag_TN_{name}_{L}_{H}.json"
    json.dump({"night_rule": DEFAULT_NIGHT_RULE, "n_windows": int(len(starts)),
               "rows": [dict(lag=r[0], mae_base=r[1], mae_base_phys=r[2], mae=r[3],
                             gain_vs_physics=r[4], peak_gain_vs_physics=r[5], r2=r[6])
                        for r in rows]},
              open(out, "w"), indent=2)
    print(f"\nsaved {out.name}")
    print("\n% LaTeX rows:")
    for lab, raw, phys, sapra, g, pg, r2 in rows:
        print(f"{lab} & {raw:.1f} & {phys:.1f} & {sapra:.1f} & {g:+.1f}\\% & "
              f"{pg:+.1f}\\% & {r2:.3f} \\\\")


if __name__ == "__main__":
    main()
