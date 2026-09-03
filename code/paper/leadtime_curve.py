"""Lead-time error curve for Trung Nam (LSTM, H=336) + evaluation-protocol
diagnostics, addressing the reviewer question on the per-horizon summary table.

The per-horizon summary table reports one aggregate per horizon, but each horizon
is evaluated on a DIFFERENT collection of forecast windows (year_split_starts caps
the last valid origin at n_rows-L-H+1, so longer H drops tail windows) and a
different mix of target timestamps. This confounds "horizon effect" with "sample
composition". This script:

  1. Prints, per horizon, the number of test windows and the Night-MAE breakdown
     (boundary hours 18h/05h vs deep night), showing Night-MAE is the residual of
     REAL twilight generation under the hard night=0 projection, and varies only
     because each horizon samples those boundary hours differently.
  2. Produces a lead-time error curve MAE(h), h=1..336, on a COMMON origin set
     (the single H=336 model), decoupling lead time from sample composition.

Output: report/images/fig_leadtime_curve.png
Usage:  py code/trungnam/legacy/leadtime_curve.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from _common import CODE_DIR, IMG_DIR, ROOT  # noqa: F401

from adapter.spara import SapraAdapter, SapraConfig
from backbones import build_backbone
from schema import (
    TRUNGNAM_CKPT_DIR as CHECKPOINT_DIR,
    HOUR_COS_INDEX, HOUR_SIN_INDEX,
    MERGED_H24_PATH, MERGED_H168_PATH, MERGED_H336_PATH,
    NWP_LEADS_H24, NWP_LEADS_H168, NWP_LEADS_H336,
    NWP_START, NWP_VARS_PER_STEP, SCADA_COLS,
    drop_auxiliary_columns, year_split_starts,
    target_indices as resolve_target_indices,
    vars_first_nwp_to_lead_major,
)
from utils import freeze_module, resolve_device

DEV = resolve_device()
C_ALL, C_DAY = "#C44E52", "#4C72B0"


def load_frame(path):
    """Feature frame + aligned timestamp, applying the pipeline's drop-aux + dropna."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    ts_full = df["timestamp"]
    feat = drop_auxiliary_columns(df).replace([np.inf, -np.inf], np.nan)
    keep = feat.notna().all(axis=1)
    feat = feat[keep].reset_index(drop=True)
    ts = ts_full[keep].reset_index(drop=True).to_numpy()
    cols = list(feat.columns)
    tgt = resolve_target_indices(cols, context=path.name)
    return feat.to_numpy(dtype=np.float32), ts, cols, tgt


def load_series(path, horizon, full_leads, storage):
    raw, ts, cols, tgt = load_frame(path)
    vals = vars_first_nwp_to_lead_major(raw, horizon, full_leads) if storage == "vars_first" else raw
    return vals, ts, tgt


# ---------------------------------------------------------------------------
# 1. Evaluation-protocol diagnostics across horizons (model-free)
# ---------------------------------------------------------------------------
def horizon_diagnostics():
    print("\n=== Per-horizon evaluation-protocol diagnostics (Trung Nam) ===")
    specs = [(24, 24, MERGED_H24_PATH, NWP_LEADS_H24, "leads_first"),
             (48, 72, MERGED_H168_PATH, NWP_LEADS_H168, "vars_first"),
             (72, 72, MERGED_H168_PATH, NWP_LEADS_H168, "vars_first"),
             (168, 72, MERGED_H168_PATH, NWP_LEADS_H168, "vars_first"),
             (336, 72, MERGED_H336_PATH, NWP_LEADS_H336, "vars_first")]
    print(f"{'H':>5} {'L':>4} {'n_test':>8} {'night_steps':>12} "
          f"{'NightMAE(W)':>12} {'boundary%':>10} {'deepnight(W)':>13}")
    for H, L, path, full_leads, storage in specs:
        # rebuild the exact frame the pipeline trains on (drop aux + dropna)
        raw, ts, cols, tgt_all = load_frame(path)
        tgt = tgt_all[0]
        ac = raw[:, tgt]
        hours = pd.to_datetime(ts).hour.to_numpy()
        n_rows2 = len(raw)
        _, _, te = year_split_starts(n_rows2, L, H)  # test starts as the pipeline computes them
        night_vals, boundary_vals, deep_vals = [], [], []
        for s in te:
            idx = np.arange(s + L, s + L + H)
            idx = idx[idx < n_rows2]
            h = hours[idx]
            a = np.abs(ac[idx])
            nmask = (h >= 18) | (h < 6)
            bmask = (h == 18) | (h == 5)
            dmask = nmask & ~bmask
            night_vals.append(a[nmask]); boundary_vals.append(a[bmask]); deep_vals.append(a[dmask])
        night = np.concatenate(night_vals); boundary = np.concatenate(boundary_vals); deep = np.concatenate(deep_vals)
        bshare = 100.0 * (boundary.sum() / max(night.sum(), 1e-9))
        print(f"{H:>5} {L:>4} {len(te):>8,} {night.size:>12,} "
              f"{night.mean():>12.1f} {bshare:>9.1f}% {deep.mean():>13.1f}")


# ---------------------------------------------------------------------------
# 2. Lead-time error curve on a common origin set (LSTM, H=336)
# ---------------------------------------------------------------------------
def leadtime_curve(name="LSTM", H=336, L=72):
    print(f"\n=== Lead-time error curve: {name} H={H} (common origins) ===")
    vals, ts, tgt = load_series(MERGED_H336_PATH, H, NWP_LEADS_H336, "vars_first")
    n_rows = len(vals)
    _, _, te = year_split_starts(n_rows, L, H)
    te = te[te + L + H <= n_rows]
    print(f"test windows (common origins): {len(te):,}")

    bb = build_backbone(name=name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=tgt)
    bb.load_state_dict(torch.load(
        CHECKPOINT_DIR / f"{name}_Hybrid/{name}_Hybrid_{L}_{H}_backbone_best.pt",
        map_location=DEV, weights_only=True))
    bb.to(DEV).eval(); freeze_module(bb)

    ad_sd = torch.load(
        CHECKPOINT_DIR / f"SAPRA/SAPRA_{name}_{L}_{H}_adapter_best.pt",
        map_location=DEV, weights_only=True)
    regime_hidden = ad_sd["regime_net.0.weight"].shape[0]  # match trained ckpt
    peak = float(np.nanmax(vals[:, tgt[0]]))
    cfg = SapraConfig(horizon=H, target_dim=2, input_dim=NWP_START + H * NWP_VARS_PER_STEP,
                      nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP,
                      nwp_lead_times=H, hour_sin_index=HOUR_SIN_INDEX,
                      hour_cos_index=HOUR_COS_INDEX, residual_scale=1.0,
                      gate_bias_keep=0.3, daily_hidden=64, nano_hidden=16,
                      regime_hidden=regime_hidden, dropout=0.1, peak_capacity=peak)
    ad = SapraAdapter(cfg).to(DEV)
    ad.load_state_dict(ad_sd); ad.eval()

    # accumulate per-lead sums
    sae_all = np.zeros(H); n_all = np.zeros(H)
    sae_day = np.zeros(H); n_day = np.zeros(H)
    act_sum = np.zeros(H)
    night_pred_max = 0.0
    bs = 8
    with torch.no_grad():
        for i in range(0, len(te), bs):
            starts = te[i:i + bs]
            x = np.stack([vals[s:s + L] for s in starts])
            y = np.stack([vals[s + L:s + L + H][:, tgt[0]] for s in starts])  # AC actual
            xt = torch.from_numpy(x).to(DEV)
            yb = bb(xt[:, :, :SCADA_COLS])
            pred = ad(xt, yb).y_pred[:, :, 0].cpu().numpy()  # AC pred
            # night per step from origin hour
            oh = pd.to_datetime(ts[starts + L - 1]).hour.to_numpy()
            leads = np.arange(1, H + 1)
            hod = (oh[:, None] + leads[None, :]) % 24
            night = (hod >= 18) | (hod < 6)
            ae = np.abs(pred - y)
            sae_all += ae.sum(0); n_all += ae.shape[0]
            day = ~night
            sae_day += (ae * day).sum(0); n_day += day.sum(0)
            act_sum += np.abs(y).sum(0)
            if night.any():
                night_pred_max = max(night_pred_max, float(np.abs(pred[night]).max()))
    mae_all = sae_all / np.maximum(n_all, 1)
    mae_day = sae_day / np.maximum(n_day, 1)
    mean_act = act_sum / np.maximum(n_all, 1)
    print(f"max |pred| at night steps = {night_pred_max:.3g} W  (hard projection -> ~0)")
    print(f"MAE lead 1h={mae_all[0]:.0f}  24h={mae_all[23]:.0f}  "
          f"168h={mae_all[167]:.0f}  336h={mae_all[-1]:.0f} W")

    leads = np.arange(1, H + 1)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(leads, mae_all / 1000, color=C_ALL, lw=1.4, label="MAE (all steps)")
    ax.plot(leads, mae_day / 1000, color=C_DAY, lw=1.4, label="MAE (day steps only)")
    for d in range(24, H, 24):
        ax.axvline(d, color="grey", lw=0.3, alpha=0.35)
    ax.set_xlabel("Lead time (hours)")
    ax.set_ylabel("AC MAE (kW)")
    ax.set_title(f"Lead-resolved error on a common origin set ({name}, H={H})",
                 fontsize=10.5)
    ax.set_xlim(1, H); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(IMG_DIR / "fig_leadtime_curve.png", dpi=200,
                                    bbox_inches="tight")
    plt.close(fig)
    print("saved fig_leadtime_curve.png")


if __name__ == "__main__":
    horizon_diagnostics()
    leadtime_curve()
