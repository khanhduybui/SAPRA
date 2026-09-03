"""Generate journal figures for the SAPRA paper from real result artifacts.

Outputs (Report/images/):
  fig_gain_vs_horizon.png   - MAE/Peak gain trend vs horizon, both sites
  fig_dkasc_scatter.png     - SAPRA vs backbone MAE across 30 DKASC configs
  fig_dkasc_forecast.png    - representative DKASC forecast window (actual/base/SAPRA)
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from _common import IMG_DIR as IMG, ROOT
IMG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})
C_BASE, C_SAPRA, C_PEAK = "#4C72B0", "#C44E52", "#55A868"
HS = [24, 48, 72, 168, 336]

BB = ["iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS"]

# Every number below is read from the physics_control artifacts that also back the
# paper's tables, so figures and tables can never drift apart. Units: TN is stored
# in W, DKASC in kW; both are normalised to kW here.
PHYS_DIR = {"tn": ROOT / "checkpoints/trungnam/SAPRA",
            "dk": ROOT / "checkpoints/dkasc/SAPRA_DKASC"}


def physics_rows(site):
    """{(H, backbone): (raw_kW, phys_kW, sapra_kW, gain_vs_raw%, peak_gain_phys%)}."""
    scale = 1000.0 if site == "tn" else 1.0
    out = {}
    for H in HS:
        path = PHYS_DIR[site] / f"physics_control_h{H}.json"
        for r in json.load(open(path))["rows"]:
            m = r["metrics"]
            raw, sapra = m["mae_base"] / scale, m["mae"] / scale
            out[(H, r["backbone"])] = (
                raw, m["mae_base_phys"] / scale, sapra,
                (raw - sapra) / raw * 100.0, r["peak_gain_vs_physics"],
            )
    return out

# =========================================================== Fig 1: gain trend
def fig_gain():
    import statistics as st
    tn, dk = physics_rows("tn"), physics_rows("dk")
    TN = {"mae": [st.mean(tn[(H, b)][3] for b in BB) for H in HS],
          "peak": [st.mean(tn[(H, b)][4] for b in BB) for H in HS]}
    dk_mae = [st.mean(dk[(H, b)][3] for b in BB) for H in HS]
    dk_peak = [st.mean(dk[(H, b)][4] for b in BB) for H in HS]
    x = np.arange(len(HS))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for a, key, title in [(ax[0], "mae", "(a) Overall MAE improvement"),
                          (ax[1], "peak", "(b) Peak-region improvement")]:
        tn = TN[key]; dkv = dk_mae if key == "mae" else dk_peak
        a.plot(x, tn, "o-", color=C_BASE, lw=2, ms=7, label="Trung Nam (VN)")
        a.plot(x, dkv, "s--", color=C_SAPRA, lw=2, ms=7, label="DKASC (AU)")
        a.set_xticks(x); a.set_xticklabels([f"{h}h" for h in HS])
        a.set_xlabel("Forecast horizon"); a.set_ylabel("Gain (%)")
        a.set_title(title, fontsize=11); a.axhline(0, color="k", lw=0.6)
        a.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(IMG / "fig_gain_vs_horizon.png"); plt.close(fig)
    print("saved fig_gain_vs_horizon.png")

# =========================================================== Fig 2: scatter
def fig_scatter():
    dk = physics_rows("dk")
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    for i, H in enumerate(HS):
        pts = [(dk[(H, b)][0], dk[(H, b)][2]) for b in BB]
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, color=cmap(i/4), s=55, edgecolor="k", lw=0.4,
                   label=f"{H}h", zorder=3)
    lo, hi = 6.0, 11.0
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.7, label="y = x (no change)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("MAE backbone (kW)"); ax.set_ylabel("MAE SAPRA (kW)")
    ax.set_title("SAPRA vs backbone — 30 DKASC configs", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(IMG / "fig_dkasc_scatter.png"); plt.close(fig)
    print("saved fig_dkasc_scatter.png")

# =========================================================== Fig 3: forecast window
def fig_forecast():
    import torch
    import train_dkasc as T
    from adapter.spara import SapraAdapter, SapraConfig
    from backbones import build_backbone
    from schema import DKASC_CKPT_DIR as CHECKPOINT_DIR, NWP_VARS_PER_STEP
    from utils import DEFAULT_NIGHT_RULE, night_masks_for_windows
    H, L, name = 72, 72, "LSTM"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_v, m_ts = T.load_merged(H)
    te = T.contiguous_starts(m_ts, L, H, T.ADAPTER_TEST_YEARS)
    bb = build_backbone(name=name, lookback=L, horizon=H, input_dim=T.SCADA_COLS,
                        target_indices=(T.TARGET_INDEX,), **T.BACKBONE_PARAMS).to(dev)
    bb.load_state_dict(torch.load(CHECKPOINT_DIR/"DKASC_backbone"/f"{name}_{L}_{H}.pt",
                                  map_location=dev, weights_only=True))
    bb.eval()
    peak = float(np.nanmax(m_v[:, T.TARGET_INDEX]))
    ad = SapraAdapter(SapraConfig(
        horizon=H, target_dim=1, input_dim=T.SCADA_COLS+H*NWP_VARS_PER_STEP,
        nwp_start_col=T.SCADA_COLS, nwp_vars_per_step=NWP_VARS_PER_STEP, nwp_lead_times=H,
        scada_cols=T.SCADA_COLS, ac_power_index=T.TARGET_INDEX,
        regime_radiation_indices=T.REGIME_RAD_INDICES, hour_sin_index=T.HOUR_SIN_IDX,
        hour_cos_index=T.HOUR_COS_IDX, month_sin_index=T.MONTH_SIN_IDX,
        month_cos_index=T.MONTH_COS_IDX, peak_capacity=peak, **T.ADAPTER_PARAMS)).to(dev)
    ad.load_state_dict(torch.load(CHECKPOINT_DIR/"SAPRA_DKASC"/f"SAPRA_DKASC_{name}_{L}_{H}_adapter.pt",
                                  map_location=dev, weights_only=True))
    ad.eval()

    # pick a clear-sky-ish window with a strong peak: scan for max true peak
    best = None
    with torch.no_grad():
        for s in te[::7]:
            s = int(s)
            x = torch.from_numpy(m_v[s:s+L]).unsqueeze(0).to(dev)
            y = m_v[s+L:s+L+H, T.TARGET_INDEX]
            yb = bb(x[:, :, :T.SCADA_COLS])
            # Use the same solar-elevation projection as training/evaluation so the
            # illustrative window matches the numbers reported in the paper.
            nm = torch.from_numpy(night_masks_for_windows(
                DEFAULT_NIGHT_RULE, m_ts, [s], L, H, T.SITE_LATITUDE,
                T.SITE_LONGITUDE, T.SITE_UTC_OFFSET_HOURS)).to(dev)
            yp = ad(x, yb, night_mask=nm).y_pred[0, :, 0].cpu().numpy()
            base = yb[0, :, 0].cpu().numpy()
            score = y.max()  # prefer high-peak windows
            if best is None or score > best[0]:
                best = (score, y.copy(), base.copy(), yp.copy())
    _, y, base, yp = best
    t = np.arange(H)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.fill_between(t, 0, y, color="#F5C518", alpha=0.18, label="_")
    ax.plot(t, y, color="k", lw=2.2, label="Actual")
    ax.plot(t, base, color=C_BASE, lw=1.6, ls="--", label="Backbone (LSTM)")
    ax.plot(t, yp, color=C_SAPRA, lw=1.8, label="SAPRA")
    for d in range(24, H, 24):
        ax.axvline(d, color="grey", lw=0.5, alpha=0.5)
    ax.set_xlabel("Hour within forecast horizon (H=72)"); ax.set_ylabel("AC power (kW)")
    ax.set_title("Representative forecast window — DKASC (LSTM, H=72)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3); ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(IMG / "fig_dkasc_forecast.png"); plt.close(fig)
    mae_b = np.abs(base-y).mean(); mae_s = np.abs(yp-y).mean()
    print(f"saved fig_dkasc_forecast.png  (window MAE base={mae_b:.2f} SAPRA={mae_s:.2f} kW)")

if __name__ == "__main__":
    fig_gain()
    fig_scatter()
    fig_forecast()
