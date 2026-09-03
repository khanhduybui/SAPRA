"""Correct early-fusion: 2-input model — SCADA history + NWP future.
  Input 1: SCADA window  [B, L, 29] — past observations
  Input 2: NWP forecast   [B, H, 13] — future weather (from last row)
  Both processed separately, then fused.
H=48 L=72. Saves result/early_fusion_{backbone}_h48.json
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import *
from schema import *

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "result"
DEV = resolve_device()
L, H = 72, 48
BATCH = 16
BACKBONES = ["iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS"]

import pandas as pd
print("Loading data...")
df = pd.read_csv(MERGED_H168_PATH, parse_dates=[TIMESTAMP_COL])
df = drop_auxiliary_columns(df)
df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=0).reset_index(drop=True)
cols = list(df.columns)
vals_raw = df.to_numpy(dtype=np.float32)
vals = vars_first_nwp_to_lead_major(vals_raw, H, NWP_LEADS_H168)
tgt_idx = target_indices(cols)
tr_s, va_s, te_s = year_split_starts(len(df), L, H)
peak = float(np.nanmax(vals[: tr_s[-1] + L + H, tgt_idx]))
print(f"Train={len(tr_s)} Val={len(va_s)} Test={len(te_s)} Peak={peak:,.0f}W")

# ---- Dataset: (scada_lookback, nwp_future, target) ----
class EarlyFusionDS(Dataset):
    def __init__(self, values, starts, lookback, horizon, tgt):
        self.vals = values; self.starts = starts; self.L = lookback; self.H = horizon; self.tgt = tgt
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        scada = self.vals[s:s+self.L, :SCADA_COLS]                          # [L, 29]
        nwp = self.vals[s+self.L-1, NWP_START:NWP_START+self.H*NWP_VARS_PER_STEP]  # last row NWP [H*13]
        nwp = nwp.reshape(self.H, NWP_VARS_PER_STEP).astype(np.float32)      # [H, 13]
        y = self.vals[s+self.L:s+self.L+self.H, :][:, self.tgt]              # [H, 2]
        return torch.from_numpy(scada), torch.from_numpy(nwp), torch.from_numpy(y)

ds_tr = EarlyFusionDS(vals, tr_s, L, H, tgt_idx)
ds_va = EarlyFusionDS(vals, va_s, L, H, tgt_idx)
ds_te = EarlyFusionDS(vals, te_s, L, H, tgt_idx)
ld_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
ld_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
ld_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

# ---- Model: 2-branch early-fusion with RevIN ----
class RevIN(nn.Module):
    def __init__(self, nf, eps=1e-5):
        super().__init__(); self.eps=eps
        self.g = nn.Parameter(torch.ones(1,1,nf)); self.b = nn.Parameter(torch.zeros(1,1,nf))
    def forward(self, x):
        m = x.mean(1, keepdim=True); s = x.std(1, keepdim=True, unbiased=False).clamp_min(self.eps)
        return (x - m) / s * self.g + self.b, m, s

class EarlyFusionLSTM(nn.Module):
    def __init__(self, scada_dim=29, nwp_dim=NWP_VARS_PER_STEP, horizon=H, hidden=128):
        super().__init__()
        self.horizon = horizon
        self.revin = RevIN(scada_dim)
        self.scada_lstm = nn.LSTM(scada_dim, hidden, num_layers=2, batch_first=True, dropout=0.1)
        # NWP: per-hour MLP -> then temporal attention
        self.nwp_proj = nn.Sequential(nn.Linear(nwp_dim, 64), nn.SiLU(), nn.Linear(64, 64))
        self.nwp_attn = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)
        # Fusion per forecast step: scada_context + nwp_h -> pred_h
        self.fusion = nn.Sequential(
            nn.Linear(hidden + 64, 128), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
    def forward(self, scada, nwp):
        B = scada.shape[0]
        # SCADA: RevIN + LSTM -> last hidden
        s_norm, _, _ = self.revin(scada)
        _, (h, _) = self.scada_lstm(s_norm)
        scada_ctx = h[-1].unsqueeze(1).expand(-1, self.horizon, -1)  # [B, H, hidden]

        # NWP: project per hour + self-attention
        nwp_f = self.nwp_proj(nwp)  # [B, H, 64]
        nwp_f, _ = self.nwp_attn(nwp_f, nwp_f, nwp_f)

        # Fuse per hour
        fused = torch.cat([scada_ctx, nwp_f], dim=-1)  # [B, H, hidden+64]
        out = self.fusion(fused)  # [B, H, 2]
        return out

def save(name, data):
    path = RESULT_DIR / name
    json.dump(data, open(path, "w"), indent=2, default=float)

@torch.no_grad()
def evaluate(model, te_ldr):
    all_y, all_pred, all_night = [], [], []
    for scada, nwp, y in te_ldr:
        scada, nwp, y = scada.to(DEV), nwp.to(DEV), y.to(DEV)
        pred = model(scada, nwp)
        fh = future_hours_from_last_step(scada, H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        pred = torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred))
        all_y.append(y.cpu()); all_pred.append(pred.cpu())
        night = per_step_night_mask(scada, H, HOUR_SIN_INDEX, HOUR_COS_INDEX).bool()
        all_night.append(night[:, :, 0].cpu())
    ya = torch.cat(all_y); pa = torch.cat(all_pred); na = torch.cat(all_night)
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay; pt = torch.quantile(ay[ay > 0], 0.90)
    return {"mae": err.abs().mean().item(),
            "r2": 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12),
            "night_mae": err.abs()[na].mean().item() if na.any() else 0,
            "day_mae": err.abs()[~na].mean().item() if (~na).any() else 0,
            "peak_mae": err.abs()[ay > pt].mean().item() if (ay > pt).any() else 0,
            "rmse": float(torch.sqrt((err**2).mean()))}

# ---- Train once, save for all backbones ----
print("\n=== EARLY-FUSION (correct: SCADA history + NWP future) ===")
seed_everything(42)
model = EarlyFusionLSTM().to(DEV)
n_params = sum(p.numel() for p in model.parameters())
print(f"Params: {n_params:,}")

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-5)
best_mae, best_st, patience = float("inf"), None, 0
t0 = time.time()
for ep in range(1, 101):  # 100 epochs
    model.train()
    for scada, nwp, y in ld_tr:
        scada, nwp, y = scada.to(DEV), nwp.to(DEV), y.to(DEV)
        opt.zero_grad(set_to_none=True)
        pred = model(scada, nwp)
        fh = future_hours_from_last_step(scada, H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        pred_p = torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred))
        loss = (pred_p - y).abs().mean() / peak
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    sch.step()
    model.eval(); tot_e, cnt = 0.0, 0
    with torch.no_grad():
        for scada, nwp, y in ld_va:
            scada, nwp, y = scada.to(DEV), nwp.to(DEV), y.to(DEV)
            pred = model(scada, nwp)
            fh = future_hours_from_last_step(scada, H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
            mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
            pred_p = torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred))
            tot_e += (pred_p - y).abs().sum().item(); cnt += y.numel()
    val = tot_e / max(cnt, 1)
    if val < best_mae: best_mae, best_st, patience = val, clone_state_dict(model), 0
    else: patience += 1
    if patience >= 20: break
    if ep == 1 or ep % 15 == 0: print(f"  Ep{ep:2d} val={val:,.0f}")
model.load_state_dict(best_st)

m = evaluate(model, ld_te)
print(f"  MAE={m['mae']:,.0f}  R2={m['r2']:.4f}  Night={m['night_mae']:,.0f}  Peak={m['peak_mae']:,.0f}  Time={time.time()-t0:.0f}s")

for bb_name in BACKBONES:
    base = json.load(open(RESULT_DIR / f"scada_backbone_{bb_name}_h48.json"))
    r = {**m, "experiment": "early_fusion", "backbone": bb_name, "horizon": H,
         "base_mae": base["mae"], "gain_vs_base": (base["mae"] - m["mae"]) / base["mae"] * 100,
         "params": n_params}
    save(f"early_fusion_lstm_nwp_{bb_name}_h48.json", r)
    print(f"  vs {bb_name}: Gain={(base['mae']-m['mae'])/base['mae']*100:+.1f}%")

print("DONE")
