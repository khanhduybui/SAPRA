"""Fix early-fusion: use actual backbone architecture per backbone, not just LSTM.
Re-run early-fusion for all 6 backbones with SCADA+NWP concatenated input.
H=48 L=72.
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import build_backbone
from data import WindowDataset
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

nwp_cols = H * NWP_VARS_PER_STEP
vals_ef = np.concatenate([vals[:, :SCADA_COLS], vals[:, NWP_START:NWP_START + nwp_cols]], axis=1).astype(np.float32)
ef_input_dim = SCADA_COLS + nwp_cols

ef_ds_te = WindowDataset(vals_ef, te_s, L, H, tgt_idx)
ef_ld_te = DataLoader(ef_ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

def save(name, bb_name, data):
    path = RESULT_DIR / f"{name}_{bb_name}_h48.json"
    json.dump(data, open(path, "w"), indent=2, default=float)

@torch.no_grad()
def evaluate_ef(model, te_ldr):
    all_y, all_pred, all_night = [], [], []
    for x, y, _ in te_ldr:
        x, y = x.to(DEV), y.to(DEV); pred = model(x)
        fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        pred_p = torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred))
        all_y.append(y.cpu()); all_pred.append(pred_p.cpu())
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

for bb_name in BACKBONES:
    seed_everything(42)
    print(f"\n{'='*50}")
    print(f"EARLY-FUSION: {bb_name}")
    print(f"{'='*50}")

    # Load original backbone checkpoint to detect arch params
    ckpt_path = ROOT / f"checkpoint/{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"
    if not ckpt_path.exists():
        print(f"  SKIP: no checkpoint"); continue
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    # Detect architecture params from checkpoint
    kwargs = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"):
            kwargs["hidden_dim"] = v.shape[0]; break

    # Build backbone with expanded input (SCADA + NWP)
    ef_bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=ef_input_dim,
                           target_indices=tgt_idx, **kwargs).to(DEV)

    # Train from scratch
    ef_ds_tr = WindowDataset(vals_ef, tr_s, L, H, tgt_idx)
    ef_ds_va = WindowDataset(vals_ef, va_s, L, H, tgt_idx)
    ef_tr = DataLoader(ef_ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    ef_va = DataLoader(ef_ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)

    opt = torch.optim.AdamW(ef_bb.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    best_loss, best_st, patience = float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, 26):
        ef_bb.train()
        for x, y, _ in ef_tr:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True)
            (ef_bb(x) - y).abs().mean().backward()
            torch.nn.utils.clip_grad_norm_(ef_bb.parameters(), 1.0); opt.step()
        ef_bb.eval(); tot_e, cnt = 0.0, 0
        with torch.no_grad():
            for x, y, _ in ef_va:
                x, y = x.to(DEV), y.to(DEV)
                tot_e += (ef_bb(x) - y).abs().sum().item(); cnt += y.numel()
        val = tot_e / max(cnt, 1); sch.step(val)
        if val < best_loss: best_loss, best_st, patience = val, clone_state_dict(ef_bb), 0
        else: patience += 1
    ef_bb.load_state_dict(best_st)

    m = evaluate_ef(ef_bb, ef_ld_te)
    base = json.load(open(RESULT_DIR / f"scada_backbone_{bb_name}_h48.json"))
    m["experiment"] = "early_fusion"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base["mae"]; m["gain_vs_base"] = (base["mae"] - m["mae"]) / base["mae"] * 100
    save("early_fusion_lstm_nwp", bb_name, m)
    print(f"  MAE={m['mae']:,.0f}  Gain={m['gain_vs_base']:+.1f}%  Time={time.time()-t0:.0f}s")
    del ef_bb; torch.cuda.empty_cache()

print("\nDONE: Early-fusion fixed for all 6 backbones")
