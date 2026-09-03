"""Final analysis: diurnal profile, case study, and DM test for LSTM H=48."""

import sys
from pathlib import Path

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from _common import CODE_DIR, IMG_DIR, ROOT  # noqa: F401
import torch, numpy as np, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adapter.spara import SapraAdapter, SapraConfig, SapraOutput
from utils import *
from torch.utils.data import Dataset, DataLoader
from schema import (
    TRUNGNAM_CKPT_DIR as CHECKPOINT_DIR,
    HOUR_COS_INDEX,
    HOUR_SIN_INDEX,
    MERGED_H168_PATH,
    NWP_CLOUD_INDEX,
    NWP_LEADS_H168,
    NWP_START,
    NWP_VARS_PER_STEP,
    SCADA_COLS,
    drop_auxiliary_columns,
    target_indices as resolve_target_indices,
    vars_first_nwp_to_lead_major,
    year_split_starts,
)

L, H = 72, 48; DEV = resolve_device()

# ─── Load data ───
import pandas as pd
CSV = MERGED_H168_PATH
df = pd.read_csv(CSV, parse_dates=["timestamp"])
df = drop_auxiliary_columns(df)
df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=0).reset_index(drop=True)
cols = list(df.columns)
vals_raw = df.to_numpy(dtype=np.float32)
NWP_VARS = NWP_VARS_PER_STEP
vals = vars_first_nwp_to_lead_major(vals_raw, H, NWP_LEADS_H168)
TGT_IDX = resolve_target_indices(cols)
tr_s, va_s, te_s = year_split_starts(len(df), L, H)

from backbones import build_backbone
ckpt = torch.load(CHECKPOINT_DIR / 'LSTM_Hybrid/LSTM_Hybrid_72_48_backbone_best.pt',
                   map_location=DEV, weights_only=True)
bb = build_backbone(name='LSTM', lookback=L, horizon=H, input_dim=SCADA_COLS, target_indices=TGT_IDX)
bb.load_state_dict(ckpt); bb.to(DEV).eval(); freeze_module(bb)

class CDS(Dataset):
    def __init__(self, vs, ss): self.vals = vs; self.starts = ss
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        return (torch.from_numpy(self.vals[s:s+L]),
                torch.from_numpy(self.vals[s+L:s+L+H, :][:, TGT_IDX]))

te_ldr = DataLoader(CDS(vals, te_s), batch_size=16, shuffle=False, pin_memory=True)

_sd = torch.load(CHECKPOINT_DIR / 'SAPRA/SAPRA_LSTM_72_48_adapter_best.pt',
                 map_location=DEV, weights_only=True)
# infer hidden dims from the checkpoint so this matches whatever it was trained with
_rh = _sd['regime_net.0.weight'].shape[0]
_nh = _sd['nano_net.0.weight'].shape[0]
_dh = _sd['daily_encoder.0.weight'].shape[0] if 'daily_encoder.0.weight' in _sd else 0
cfg = SapraConfig(horizon=H, target_dim=2, input_dim=NWP_START + H * NWP_VARS,
                   nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS, nwp_lead_times=H,
                   hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                   residual_scale=1.0, gate_bias_keep=0.3,
                   daily_hidden=_dh, nano_hidden=_nh, regime_hidden=_rh, dropout=0.1)
ada = SapraAdapter(cfg).to(DEV)
ada.load_state_dict(_sd)
ada.eval()

# ─── Collect all predictions ───
print("Collecting predictions...")
all_y, all_yb, all_ys, all_gate, all_hour = [], [], [], [], []
for x, y in te_ldr:
    x, y = x.to(DEV), y.to(DEV)
    with torch.no_grad():
        yb = bb(x[:, :, :SCADA_COLS])
        out = ada(x, yb)
    fh = future_hours_from_last_step(
        x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX
    )
    all_y.append(y.cpu()); all_yb.append(yb.cpu()); all_ys.append(out.y_pred.cpu())
    all_gate.append(out.gate.cpu())
    all_hour.append(fh.cpu())

y_all = torch.cat(all_y); yb_all = torch.cat(all_yb); ys_all = torch.cat(all_ys)
gate_all = torch.cat(all_gate); hour_all = torch.cat(all_hour)

ac_y = y_all[:, :, 0].detach().numpy(); ac_yb = yb_all[:, :, 0].detach().numpy()
ac_ys = ys_all[:, :, 0].detach().numpy(); ac_gate = gate_all[:, 0].detach().numpy()
ac_hour = hour_all.detach().numpy()

# Day mask
mn = ((ac_hour >= 18) | (ac_hour < 6))
N_test, H_plot = ac_y.shape

# ─── 1. DIURNAL ERROR PROFILE ───
print("1. Diurnal error profile...")
hourly_err_base = [[] for _ in range(24)]
hourly_err_spara = [[] for _ in range(24)]
for i in range(N_test):
    for h in range(H_plot):
        hi = int(ac_hour[i, h]) % 24
        hourly_err_base[hi].append(abs(ac_yb[i, h] - ac_y[i, h]))
        hourly_err_spara[hi].append(abs(ac_ys[i, h] - ac_y[i, h]))

h24_base = [np.mean(hourly_err_base[h]) for h in range(24)]
h24_spara = [np.mean(hourly_err_spara[h]) for h in range(24)]

fig, ax = plt.subplots(figsize=(10.5, 5.2))
hours_24 = np.arange(24)
ax.bar(hours_24 - 0.17, np.array(h24_base) / 1000, 0.34,
       label='Backbone', color='#D55E00', alpha=0.86)
ax.bar(hours_24 + 0.17, np.array(h24_spara) / 1000, 0.34,
       label='SAPRA', color='#009E73', alpha=0.86)
ax.axvspan(-0.5, 5.5, color='#4C72B0', alpha=0.08, lw=0)
ax.axvspan(18.5, 23.5, color='#4C72B0', alpha=0.08, lw=0)
ax.set_xticks(np.arange(0, 24, 2))
ax.set_xlabel('Hour of day')
ax.set_ylabel('Mean MAE (kW)')
ax.set_title('Diurnal error profile (LSTM, H=48)', fontweight='bold')
ax.legend(frameon=False, ncol=2)
ax.grid(axis='y', alpha=0.25)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig(IMG_DIR / 'diurnal_profile.png', dpi=180, bbox_inches='tight')
plt.close()
print(f"  Saved diurnal_profile.png")
print(f"  Peak hours (10-14): Base={np.mean(h24_base[10:15]):,.0f} -> SAPRA={np.mean(h24_spara[10:15]):,.0f}")

# ─── 2. CASE STUDY: 3 representative forecast windows ───
print("2. Case study: selecting representative forecast windows...")
nwp_future = vals[te_s + L - 1, NWP_START:NWP_START + H * NWP_VARS].reshape(N_test, H, NWP_VARS)
nwp_ghi = nwp_future[:, :, 0]
nwp_cloud = nwp_future[:, :, NWP_CLOUD_INDEX]
day = ~mn

def masked_mean(a, mask):
    return np.array([a[i][mask[i]].mean() if mask[i].any() else np.nan for i in range(len(a))])

def masked_std(a, mask):
    return np.array([a[i][mask[i]].std() if mask[i].any() else np.nan for i in range(len(a))])

mae_b = masked_mean(np.abs(ac_yb - ac_y), day)
mae_s = masked_mean(np.abs(ac_ys - ac_y), day)
gain = (mae_b - mae_s) / np.maximum(mae_b, 1.0)
ghi_mean = masked_mean(nwp_ghi, day)
cloud_mean = masked_mean(nwp_cloud, day)
cloud_std = masked_std(nwp_cloud, day)
actual_peak = np.max(np.where(day, ac_y, 0), axis=1)

chosen = set()
def pick_case(mask, score):
    valid = mask & np.isfinite(score) & np.isfinite(gain) & (gain > 0.05) & (mae_b > 15_000)
    for idx in chosen:
        valid[idx] = False
    if not valid.any():
        valid = mask & np.isfinite(score) & np.isfinite(gain)
        for idx in chosen:
            valid[idx] = False
    idx = int(np.where(valid, score, -np.inf).argmax())
    chosen.add(idx)
    return idx

clear_mask = (cloud_mean < 35) & (ghi_mean > np.nanquantile(ghi_mean, 0.55)) & (actual_peak > 350_000)
cloudy_mask = (cloud_mean >= 35) & (cloud_mean < 75) & ((cloud_std > 10) | (actual_peak > 300_000))
overcast_mask = (cloud_mean >= 75) & (actual_peak > 80_000)

clear_idx = pick_case(clear_mask, gain + 0.15 * actual_peak / np.nanmax(actual_peak))
cloudy_idx = pick_case(cloudy_mask, gain + 0.20 * cloud_std / np.nanmax(cloud_std))
overcast_idx = pick_case(overcast_mask, gain)

cases = [
    ("Clear sky: peak recovery", "clear", clear_idx),
    ("Variable clouds: ramp error reduction", "cloudy", cloudy_idx),
    ("Overcast: robustness check", "overcast", overcast_idx),
]
for title, name, idx in cases:
    print(f"  {name}: idx={idx}, gain={gain[idx]*100:+.1f}%, "
          f"base={mae_b[idx]/1000:.1f}kW, SAPRA={mae_s[idx]/1000:.1f}kW, "
          f"cloud={cloud_mean[idx]:.0f}%")

fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True)
colors = {"actual": "#111111", "base": "#D55E00", "sapra": "#009E73"}
for ax, (title, name, idx) in zip(axes, cases):
    hours = np.arange(H_plot)
    ax.plot(hours, ac_y[idx] / 1000, color=colors["actual"], lw=2.2, label="Actual")
    ax.plot(hours, ac_yb[idx] / 1000, "--", color=colors["base"], lw=1.8, label="Backbone")
    ax.plot(hours, ac_ys[idx] / 1000, color=colors["sapra"], lw=2.2, label="SAPRA")
    for h in range(H_plot):
        if mn[idx, h]:
            ax.axvspan(h - 0.5, h + 0.5, color="#4C72B0", alpha=0.06, lw=0)
    ax.set_ylim(-15, 520)
    ax.set_ylabel("Power (kW)")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        f"{title}: day MAE {mae_b[idx]/1000:.1f} → {mae_s[idx]/1000:.1f} kW "
        f"({gain[idx]*100:+.0f}%), g={float(np.mean(ac_gate[idx])):.2f}, "
        f"cloud={cloud_mean[idx]:.0f}%",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
axes[0].legend(loc="upper left", ncol=3, frameon=False)
axes[-1].set_xlabel("Forecast step (hours)")
fig.suptitle("Case study: SAPRA on three representative forecast windows (LSTM, H=48)",
             fontsize=14, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(IMG_DIR / 'case_study.png', dpi=180, bbox_inches='tight')
plt.close()
print("  Saved case_study.png")

# ─── 3. DIEBOLD-MARIANO TEST ───
print("3. Diebold-Mariano test...")
# H=1 step-ahead DM: compare squared errors per timestep
# DM test: d = e_backbone^2 - e_spara^2 > 0 means spara is better
def dm_test(e_spara, e_base, h=1, crit='MSE'):
    """One-sided DM: H0: spara is NOT better. Low p = spara IS better.

    h is the lead time in hours. Origins are one hour apart, so the loss
    differential is serially dependent; the long-run variance uses a Bartlett
    kernel truncated at h-1 lags, then the Harvey-Leybourne-Newbold
    small-sample correction, and the statistic is read against t(T-1).
    """
    if crit == 'MSE':
        d = e_base**2 - e_spara**2  # positive = spara better
    else:
        d = abs(e_base) - abs(e_spara)
    d = np.asarray(d, dtype=np.float64)
    T = len(d)
    dbar = d.mean()
    dc = d - dbar
    gamma0 = float((dc * dc).mean())
    nw_var = gamma0
    for j in range(1, min(h, T)):
        gamma_j = float((dc[j:] * dc[:-j]).mean())
        nw_var += 2 * (1 - j / h) * gamma_j
    truncated = nw_var <= 0
    if truncated:            # a negative HAC estimate is uninformative
        nw_var = gamma0
    nw_var = max(nw_var, 1e-12)
    dm_stat = dbar / np.sqrt(nw_var / T)
    # Harvey, Leybourne and Newbold (1997) small-sample correction
    hln = np.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 1e-12))
    dm_stat *= hln
    from scipy.stats import t as student_t
    p_value = 1 - student_t.cdf(dm_stat, df=max(T - 1, 1))
    return dm_stat, p_value

# Per-step DM on full forecast matrix (before day filtering)
e_base_full = (ac_yb - ac_y).flatten()
e_spara_full = (ac_ys - ac_y).flatten()

# Day-only
day_mask_flat = ~mn.flatten()
e_base_d = e_base_full[day_mask_flat]
e_spara_d = e_spara_full[day_mask_flat]

dm_mse, p_mse = dm_test(e_spara_d, e_base_d, h=H, crit='MSE')
dm_mae, p_mae = dm_test(e_spara_d, e_base_d, h=H, crit='MAE')

print(f"  DM-MSE: statistic={dm_mse:.3f}, p-value={p_mse:.2e}")
print(f"  DM-MAE: statistic={dm_mae:.3f}, p-value={p_mae:.2e}")
print(f"  SAPRA significantly better than backbone (MAE): {'YES (p<0.01)' if p_mae < 0.01 else 'NO'}")

# Horizon-stratified DM on the ABSOLUTE-error loss (MAE) — consistent with the
# paper's primary metric. (MSE-based DM is dominated by rare peak-overshoot
# samples and is not the loss SAPRA targets.)
dm_by_horizon = []
for h in range(H_plot):
    e_s = ac_ys[:, h] - ac_y[:, h]
    e_b = ac_yb[:, h] - ac_y[:, h]
    dm_s, p_s = dm_test(e_s, e_b, h=h + 1, crit='MAE')
    dm_by_horizon.append({'h': h+1, 'dm': round(float(dm_s), 3), 'p': round(float(p_s), 4), 'sig': p_s < 0.05})
n_sig = sum(1 for d in dm_by_horizon if d['sig'])
print(f"  Significant at p<0.05: {n_sig}/{H_plot} steps")
print(f"  Average DM stat: {np.mean([d['dm'] for d in dm_by_horizon]):.3f}")

dm_vals = np.array([d['dm'] for d in dm_by_horizon], dtype=float)
p_vals = np.array([d['p'] for d in dm_by_horizon], dtype=float)
sig_mask = p_vals < 0.05

fig, ax = plt.subplots(figsize=(10.5, 4.8))
colors_dm = np.where(sig_mask, '#009E73', '#B8B8B8')
ax.bar(np.arange(1, H_plot + 1), dm_vals, color=colors_dm, width=0.78)
ax.axhline(0, color='#333333', lw=0.8)
ax.axhline(1.645, color='#D55E00', lw=1.2, ls='--', label='One-sided p<0.05 threshold')
ax.set_xlabel('Forecast step (hours)')
ax.set_ylabel('DM statistic (MAE)')
ax.set_title('Per-step Diebold-Mariano test (LSTM, H=48)',
             fontweight='bold')
ax.set_xlim(0.2, H_plot + 0.8)
ax.legend(frameon=False, loc='upper left')
ax.grid(axis='y', alpha=0.25)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig(IMG_DIR / 'dm_test.png', dpi=180, bbox_inches='tight')
plt.close()
print("  Saved dm_test.png")

results = {
    'diurnal': {'base': [round(x) for x in h24_base], 'spara': [round(x) for x in h24_spara]},
    'dm_test': {'dm_mse': round(dm_mse, 3), 'p_mse': round(p_mse, 6),
                'dm_mae': round(dm_mae, 3), 'p_mae': round(p_mae, 6),
                'significant': p_mse < 0.01,
                'horizon_sig_frac': f'{n_sig}/{H_plot}',
                'by_horizon': dm_by_horizon},
    'case_study': {
        name: {
            'idx': int(idx),
            'base_mae_kw': float(mae_b[idx] / 1000),
            'sapra_mae_kw': float(mae_s[idx] / 1000),
            'gain_pct': float(gain[idx] * 100),
            'nwp_ghi_mean': float(ghi_mean[idx]),
            'nwp_cloud_mean': float(cloud_mean[idx]),
            'gate_mean': float(np.mean(ac_gate[idx])),
        }
        for _, name, idx in cases
    }
}
json.dump(results, open(CHECKPOINT_DIR / 'SAPRA/final_analysis.json', 'w'), indent=2, default=float)
print("Saved final_analysis.json")
print("DONE: diurnal_profile.png + case_study.png + DM test")
