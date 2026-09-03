"""Early-fusion per backbone: 2-input (SCADA history + NWP future), backbone-specific encoder.
Uses each backbone's encoder architecture for SCADA, Conv1D for NWP, MLP fusion decoder.
H=48 L=72. Saves result/early_fusion_{backbone}_h48.json
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import build_backbone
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
tgt_idx = (12, 16)  # AC_max, DC_max
tr_s, va_s, te_s = year_split_starts(len(df), L, H)
peak = float(np.nanmax(vals[: tr_s[-1] + L + H, tgt_idx]))
print(f"Train={len(tr_s)} Val={len(va_s)} Test={len(te_s)} Peak={peak:,.0f}W")

class EarlyFusionDS(Dataset):
    def __init__(self, values, starts, lookback, horizon, tgt):
        self.vals = values; self.starts = starts; self.L = lookback; self.H = horizon; self.tgt = tgt
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        scada = self.vals[s:s+self.L, :SCADA_COLS]
        nwp = self.vals[s+self.L-1, NWP_START:NWP_START+self.H*NWP_VARS_PER_STEP]
        nwp = nwp.reshape(self.H, NWP_VARS_PER_STEP).astype(np.float32)
        y = self.vals[s+self.L:s+self.L+self.H, :][:, self.tgt]
        return torch.from_numpy(scada), torch.from_numpy(nwp), torch.from_numpy(y)

ds_tr = EarlyFusionDS(vals, tr_s, L, H, tgt_idx)
ds_va = EarlyFusionDS(vals, va_s, L, H, tgt_idx)
ds_te = EarlyFusionDS(vals, te_s, L, H, tgt_idx)

def save(name, data):
    json.dump(data, open(RESULT_DIR / name, "w"), indent=2, default=float)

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

# ---- Build per-backbone early-fusion model ----
for bb_name in BACKBONES:
    seed_everything(42)
    print(f"\n{'='*50}")
    print(f"EARLY-FUSION: {bb_name}")
    print(f"{'='*50}")

    ckpt_path = ROOT / f"checkpoint/{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    # Detect hidden_dim
    kwargs = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"):
            kwargs["hidden_dim"] = v.shape[0]; break

    # Build a 2-input model: backbone encoder for SCADA + NWP encoder + fusion decoder
    # Strategy: build_backbone just for the encoder, extract its output, combine with NWP
    scada_bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                              target_indices=tgt_idx, **kwargs).to(DEV)

    # NWP encoder: Conv1D over time
    nwp_enc = nn.Sequential(
        nn.Conv1d(NWP_VARS_PER_STEP, 32, 5, padding=2), nn.SiLU(),
        nn.Conv1d(32, 64, 5, padding=2), nn.SiLU(),
        nn.Conv1d(64, 128, 5, padding=2), nn.SiLU(),
    ).to(DEV)

    # Fusion decoder: takes [scada_bb_output(B,H,2) + nwp_encoded(B,H,128)] -> [B,H,2]
    fusion = nn.Sequential(
        nn.Linear(2 + 128, 128), nn.SiLU(), nn.Dropout(0.1),
        nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.1),
        nn.Linear(64, 2),
    ).to(DEV)

    class EarlyFusionWrapper(nn.Module):
        def __init__(self, bb, nwp_enc, fusion):
            super().__init__(); self.bb = bb; self.nwp_enc = nwp_enc; self.fusion = fusion
        def forward(self, scada, nwp):
            yb = self.bb(scada)  # [B, H, 2] — backbone forecast
            nwp_t = nwp.transpose(1, 2)  # [B, 13, H]
            nwp_f = self.nwp_enc(nwp_t).transpose(1, 2)  # [B, H, 128]
            fused = torch.cat([yb, nwp_f], dim=-1)  # [B, H, 130]
            return self.fusion(fused)  # [B, H, 2]

    model = EarlyFusionWrapper(scada_bb, nwp_enc, fusion).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    # Freeze backbone
    for p in scada_bb.parameters(): p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,} total, {trainable:,} trainable")

    ld_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    ld_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    ld_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    best_mae, best_st, patience = float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, 51):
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
        if patience >= 12: break
        if ep == 1 or ep % 15 == 0: print(f"  Ep{ep:2d} val={val:,.0f}")
    model.load_state_dict(best_st)

    m = evaluate(model, ld_te)
    base = json.load(open(RESULT_DIR / f"scada_backbone_{bb_name}_h48.json"))
    m["experiment"] = "early_fusion"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base["mae"]; m["gain_vs_base"] = (base["mae"] - m["mae"]) / base["mae"] * 100
    m["params"] = n_params; m["trainable_params"] = trainable
    save(f"early_fusion_lstm_nwp_{bb_name}_h48.json", m)
    print(f"  MAE={m['mae']:,.0f}  Gain={m['gain_vs_base']:+.1f}%  Time={time.time()-t0:.0f}s")
    del model; torch.cuda.empty_cache()

print("\nDONE: Early-fusion per backbone")
