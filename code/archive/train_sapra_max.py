"""Full SAPRA with MAX targets (AC_max, DC_max) on 6 backbones, H=48 L=72."""
import sys, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import build_backbone
from adapter.spara import SapraAdapter, SapraConfig
from data import WindowDataset
from spara_loss import spara_loss
from utils import *
from schema import *

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "result"
DEV = resolve_device()
L, H = 72, 48
BATCH = 16
BACKBONES = ["iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS"]
TGT_IDX = (12, 16)  # AC_max, DC_max

import pandas as pd
print(f"Full SAPRA — MAX targets {TGT_IDX}")
import gc
df = pd.read_csv(MERGED_H168_PATH, parse_dates=[TIMESTAMP_COL], engine='c', low_memory=True)
df = drop_auxiliary_columns(df)
df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=0).reset_index(drop=True)
cols = list(df.columns)
vals_raw = df.to_numpy(dtype=np.float32)
vals = vars_first_nwp_to_lead_major(vals_raw, H, NWP_LEADS_H168)
tr_s, va_s, te_s = year_split_starts(len(df), L, H)
peak = float(np.nanmax(vals[: tr_s[-1] + L + H, TGT_IDX]))
print(f"Train={len(tr_s)} Val={len(va_s)} Test={len(te_s)} Peak={peak:,.0f}W\n")

class CachedDS(Dataset):
    def __init__(self, vs, ss, yb): self.vals=vs; self.starts=ss; self.y_base=yb
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        return torch.from_numpy(self.vals[s:s+L]), self.y_base[idx], torch.from_numpy(self.vals[s+L:s+L+H,:][:,TGT_IDX])

@torch.no_grad()
def precompute_backbone(bb):
    bb.eval()
    out = {}
    for split, starts in [("tr", tr_s), ("va", va_s), ("te", te_s)]:
        ds = WindowDataset(vals, starts, L, H, TGT_IDX)
        ld = DataLoader(ds, batch_size=128, shuffle=False, pin_memory=True)
        out[split] = torch.cat([bb(x[:, :, :SCADA_COLS].to(DEV)).cpu() for x, _, _ in ld])
    return out["tr"], out["va"], out["te"]

def save(name, data):
    json.dump(data, open(RESULT_DIR / name, "w"), indent=2, default=float)

@torch.no_grad()
def evaluate_sapra(ada, bb, te_ldr):
    all_y, all_pred, all_night = [], [], []
    for x, yb, y in te_ldr:
        x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
        out = ada(x, yb)
        fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        pred = torch.where(mn.bool(), torch.zeros_like(out.y_pred), out.y_pred)
        all_y.append(y.cpu()); all_pred.append(pred.cpu())
        night = per_step_night_mask(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX).bool()
        all_night.append(night[:, :, 0].cpu())
    ya = torch.cat(all_y); pa = torch.cat(all_pred); na = torch.cat(all_night)
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay; pt = torch.quantile(ay[ay > 0], 0.90)
    return {"mae": err.abs().mean().item(),
            "r2": 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12),
            "night_mae": err.abs()[na].mean().item() if na.any() else 0,
            "day_mae": err.abs()[~na].mean().item() if (~na).any() else 0,
            "peak_mae": err.abs()[ay > pt].mean().item() if (ay > pt).any() else 0,
            "rmse": float(torch.sqrt((err**2).mean()))}

# First evaluate SCADA backbone baselines with MAX targets
print("=== SCADA BACKBONE (MAX targets) ===")
for bb_name in BACKBONES:
    ckpt = torch.load(str(ROOT / f"checkpoint/{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"),
                      map_location=DEV, weights_only=True)
    kw = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"): kw["hidden_dim"] = v.shape[0]; break
    bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=TGT_IDX, **kw)
    bb.load_state_dict(ckpt); bb.to(DEV).eval()
    all_y, all_pred = [], []
    ds_te = WindowDataset(vals, te_s, L, H, TGT_IDX)
    for x, y, _ in DataLoader(ds_te, batch_size=BATCH, shuffle=False, pin_memory=True):
        x, y = x.to(DEV), y.to(DEV); pred = bb(x[:, :, :SCADA_COLS])
        fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        all_y.append(y.cpu()); all_pred.append(torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred)).cpu())
    ya = torch.cat(all_y); pa = torch.cat(all_pred)
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay; pt = torch.quantile(ay[ay > 0], 0.90)
    base_m = {"mae": err.abs().mean().item(),
              "r2": 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12),
              "peak_mae": err.abs()[ay > pt].mean().item() if (ay > pt).any() else 0}
    save(f"scada_backbone_max_{bb_name}_h48.json", {**base_m, "backbone": bb_name, "horizon": H})
    print(f"  {bb_name}: MAE={base_m['mae']:,.0f}  Peak={base_m['peak_mae']:,.0f}")
    del bb; torch.cuda.empty_cache()

# Now train Full SAPRA per backbone
for bb_name in BACKBONES:
    seed_everything(42)
    print(f"\n{'='*50}")
    print(f"FULL SAPRA (MAX): {bb_name}")
    print(f"{'='*50}")

    ckpt = torch.load(str(ROOT / f"checkpoint/{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"),
                      map_location=DEV, weights_only=True)
    kw = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"): kw["hidden_dim"] = v.shape[0]; break
    bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=TGT_IDX, **kw)
    bb.load_state_dict(ckpt); bb.to(DEV).eval(); freeze_module(bb)
    yb_tr, yb_va, yb_te = precompute_backbone(bb)

    cds_tr = CachedDS(vals, tr_s, yb_tr); cds_va = CachedDS(vals, va_s, yb_va); cds_te = CachedDS(vals, te_s, yb_te)
    ld_tr = DataLoader(cds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    ld_va = DataLoader(cds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    ld_te = DataLoader(cds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

    cfg = SapraConfig(horizon=H, target_dim=2, input_dim=SCADA_COLS + H * NWP_VARS_PER_STEP,
                      nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP, nwp_lead_times=H,
                      hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                      residual_scale=1.0, gate_bias_keep=0.3,
                      daily_hidden=64, nano_hidden=16, regime_hidden=48, dropout=0.1)
    ada = SapraAdapter(cfg).to(DEV)
    n_p = sum(p.numel() for p in ada.parameters())

    opt = torch.optim.AdamW(ada.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    best_mae, best_st, patience = float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, 51):
        ada.train()
        for x, yb, y in ld_tr:
            x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True)
            out = ada(x, yb)
            loss, _, _ = spara_loss(out.y_raw, y, yb, out.gate, x[:, :, :SCADA_COLS],
                                     Ppeak=float(peak), keep_prior_weight=0.01)
            loss.backward(); torch.nn.utils.clip_grad_norm_(ada.parameters(), 1.0); opt.step()
        sch.step()
        ada.eval(); tot_e, cnt = 0.0, 0
        with torch.no_grad():
            for x, yb, y in ld_va:
                x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
                raw = ada(x, yb).y_pred
                fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], raw.shape[1], HOUR_SIN_INDEX, HOUR_COS_INDEX)
                mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
                tot_e += (torch.where(mn.bool(), torch.zeros_like(raw), torch.relu(raw)) - y).abs().sum().item(); cnt += y.numel()
        val = tot_e / max(cnt, 1)
        if val < best_mae: best_mae, best_st, patience = val, clone_state_dict(ada), 0
        else: patience += 1
        if patience >= 12: break
        if ep == 1 or ep % 15 == 0: print(f"  Ep{ep:2d} val={val:,.0f}")
    ada.load_state_dict(best_st)

    m = evaluate_sapra(ada, bb, ld_te)
    base = json.load(open(RESULT_DIR / f"scada_backbone_max_{bb_name}_h48.json"))
    m["experiment"] = "full_sapra_max"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base["mae"]; m["gain_vs_base"] = (base["mae"] - m["mae"]) / base["mae"] * 100
    m["params"] = n_p
    save(f"full_sapra_max_{bb_name}_h48.json", m)
    torch.save(ada.state_dict(), ROOT / f"checkpoint/SAPRA/SAPRA_{bb_name}_{L}_{H}_adapter_max.pt")
    print(f"  MAE={m['mae']:,.0f}  Gain={m['gain_vs_base']:+.1f}%  Time={time.time()-t0:.0f}s")
    del bb, ada; torch.cuda.empty_cache()

print("\nDONE: Full SAPRA MAX targets, 6 backbones")
