"""Full 6-backbone ablation: NWP-only, Linear Fusion, Early-Fusion, SAPRA w/o Peak Loss.
H=48 L=72. Saves to result/{experiment}_{backbone}_h48.json
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
import _common  # noqa: F401  (puts code/ on sys.path)
from backbones import build_backbone
from adapter.spara import SapraAdapter, SapraConfig, SapraOutput
from data import WindowDataset
from spara_loss import spara_loss
from utils import *
from schema import *

ROOT, RESULT_DIR = _common.ROOT, _common.RESULT_DIR
RESULT_DIR.mkdir(parents=True, exist_ok=True)
DEV = resolve_device()
L, H = 72, 48
BATCH = 16
BACKBONES = ["iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS"]

# ---- Load data ----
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

def save(name, bb_name, data):
    path = RESULT_DIR / f"{name}_{bb_name}_h48.json"
    json.dump(data, open(path, "w"), indent=2, default=float)
    print(f"  -> {path}")

# ---- Helpers ----
class CachedDS(Dataset):
    def __init__(self, vs, ss, yb): self.vals=vs; self.starts=ss; self.y_base=yb
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        return torch.from_numpy(self.vals[s:s+L]), self.y_base[idx], torch.from_numpy(self.vals[s+L:s+L+H,:][:,tgt_idx])

@torch.no_grad()
def precompute_backbone(bb):
    bb.eval()
    out = {}
    for split, starts in [("tr", tr_s), ("va", va_s), ("te", te_s)]:
        ds = WindowDataset(vals, starts, L, H, tgt_idx)
        ld = DataLoader(ds, batch_size=128, shuffle=False, pin_memory=True)
        out[split] = torch.cat([bb(x[:, :, :SCADA_COLS].to(DEV)).cpu() for x, _, _ in ld])
    return out["tr"], out["va"], out["te"]

def train_adapter(adapter, tr_ldr, va_ldr, peak_val, epochs=50, early_stop=12, use_peak_loss=True):
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_mae, best_st, patience = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        adapter.train()
        for x, yb, y in tr_ldr:
            x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
            opt.zero_grad(set_to_none=True)
            out = adapter(x, yb)
            if use_peak_loss:
                loss, _, _ = spara_loss(out.y_raw, y, yb, out.gate, x[:, :, :SCADA_COLS],
                                         Ppeak=float(peak_val), keep_prior_weight=0.01)
            else:
                raw = out.y_raw; y_pred = out.y_pred
                L_l1 = (y_pred - y).abs().mean() / peak_val
                fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
                mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
                L_night = (mn * (torch.relu(raw) / 1000.0) ** 2).sum() / (mn.sum() + 1e-6)
                loss = L_l1 + 0.05 * L_night
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
        sch.step()
        adapter.eval(); tot_e, cnt = 0.0, 0
        with torch.no_grad():
            for x, yb, y in va_ldr:
                x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
                raw = adapter(x, yb).y_pred
                fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], raw.shape[1], HOUR_SIN_INDEX, HOUR_COS_INDEX)
                mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
                pred = torch.where(mn.bool(), torch.zeros_like(raw), torch.relu(raw))
                tot_e += (pred - y).abs().sum().item(); cnt += y.numel()
        val = tot_e / max(cnt, 1)
        if val < best_mae: best_mae, best_st, patience = val, clone_state_dict(adapter), 0
        else: patience += 1
        if patience >= early_stop: break
    adapter.load_state_dict(best_st)
    return adapter

@torch.no_grad()
def evaluate_cached(model, te_ldr):
    all_y, all_pred, all_night = [], [], []
    for x, yb, y in te_ldr:
        x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
        out = model(x, yb)
        raw = out.y_pred if hasattr(out, 'y_pred') else out
        fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], raw.shape[1], HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        pred = torch.where(mn.bool(), torch.zeros_like(raw), torch.relu(raw))
        all_y.append(y.cpu()); all_pred.append(pred.cpu())
        night = per_step_night_mask(x[:, :, :SCADA_COLS], y.shape[1], HOUR_SIN_INDEX, HOUR_COS_INDEX).bool()
        all_night.append(night[:, :, 0].cpu())
    ya = torch.cat(all_y); pa = torch.cat(all_pred); na = torch.cat(all_night)
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay; pt = torch.quantile(ay[ay > 0], 0.90)
    return {"mae": err.abs().mean().item(),
            "r2": 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12),
            "night_mae": err.abs()[na].mean().item() if na.any() else 0,
            "day_mae": err.abs()[~na].mean().item() if (~na).any() else 0,
            "peak_mae": err.abs()[ay > pt].mean().item() if (ay > pt).any() else 0,
            "rmse": float(torch.sqrt((err**2).mean()))}

@torch.no_grad()
def evaluate_window(model, te_ldr):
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

# ===================================================================
# FIRST: evaluate all SCADA backbones (needed as baseline for all comparisons)
# ===================================================================
print("\n=== SCADA BACKBONE BASELINES ===")
for bb_name in BACKBONES:
    seed_everything(42)
    ckpt_path = TRUNGNAM_CKPT_DIR / f"{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"
    if not ckpt_path.exists():
        print(f"  {bb_name}: SKIP (no checkpoint)")
        continue
    ckpt = torch.load(str(ckpt_path), map_location=DEV, weights_only=True)
    kw = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"): kw["hidden_dim"] = v.shape[0]; break
    bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=tgt_idx, **kw)
    bb.load_state_dict(ckpt); bb.to(DEV).eval()
    # Manual eval — backbone needs only SCADA cols
    all_y, all_pred, all_night = [], [], []
    ds_te_bb = WindowDataset(vals, te_s, L, H, tgt_idx)
    for x, y, _ in DataLoader(ds_te_bb, batch_size=BATCH, shuffle=False, pin_memory=True):
        x, y = x.to(DEV), y.to(DEV); pred = bb(x[:, :, :SCADA_COLS])
        fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        pred_p = torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred))
        all_y.append(y.cpu()); all_pred.append(pred_p.cpu())
        night = per_step_night_mask(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX).bool()
        all_night.append(night[:, :, 0].cpu())
    ya = torch.cat(all_y); pa = torch.cat(all_pred); na = torch.cat(all_night)
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay; pt = torch.quantile(ay[ay > 0], 0.90)
    m = {"mae": err.abs().mean().item(),
         "r2": 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12),
         "night_mae": err.abs()[na].mean().item() if na.any() else 0,
         "day_mae": err.abs()[~na].mean().item() if (~na).any() else 0,
         "peak_mae": err.abs()[ay > pt].mean().item() if (ay > pt).any() else 0,
         "rmse": float(torch.sqrt((err**2).mean()))}
    m["experiment"] = "scada_backbone"; m["backbone"] = bb_name; m["horizon"] = H
    save("scada_backbone", bb_name, m)
    print(f"  {bb_name}: MAE={m['mae']:,.0f}  Peak={m['peak_mae']:,.0f}  Night={m['night_mae']:,.0f}  R2={m['r2']:.4f}")
    del bb; torch.cuda.empty_cache()

# ===================================================================
# EXPERIMENT 1: NWP-only MLP (shared — trained once, saved per backbone)
# ===================================================================
print("\n=== NWP-ONLY MLP (shared) ===")
seed_everything(42)
ds_tr = WindowDataset(vals, tr_s, L, H, tgt_idx)
ds_va = WindowDataset(vals, va_s, L, H, tgt_idx)
ds_te = WindowDataset(vals, te_s, L, H, tgt_idx)
ld_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
ld_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
ld_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

class NwpOnlyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(H * NWP_VARS_PER_STEP, 128), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(64, H * 2),
        )
    def forward(self, x):
        B = x.shape[0]
        nwp = x[:, -1, NWP_START:NWP_START + H * NWP_VARS_PER_STEP]
        return self.net(nwp).reshape(B, H, 2)

nwp_mlp = NwpOnlyMLP().to(DEV)
opt = torch.optim.AdamW(nwp_mlp.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
best_mae, best_st, patience = float("inf"), None, 0
for ep in range(1, 51):
    nwp_mlp.train()
    for x, y, _ in ld_tr:
        x, y = x.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True)
        pred = nwp_mlp(x)
        fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
        mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
        loss = (torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred)) - y).abs().mean() / peak
        loss.backward(); torch.nn.utils.clip_grad_norm_(nwp_mlp.parameters(), 1.0); opt.step()
    sch.step()
    nwp_mlp.eval(); tot_e, cnt = 0.0, 0
    with torch.no_grad():
        for x, y, _ in ld_va:
            x, y = x.to(DEV), y.to(DEV); pred = nwp_mlp(x)
            fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
            mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
            tot_e += (torch.where(mn.bool(), torch.zeros_like(pred), torch.relu(pred)) - y).abs().sum().item(); cnt += y.numel()
    val = tot_e / max(cnt, 1)
    if val < best_mae: best_mae, best_st, patience = val, clone_state_dict(nwp_mlp), 0
    else: patience += 1
    if patience >= 12: break
nwp_mlp.load_state_dict(best_st)
m_nwp = evaluate_window(nwp_mlp, ld_te)
for bb_name in BACKBONES:
    base = json.load(open(RESULT_DIR / f"scada_backbone_{bb_name}_h48.json"))
    r = {**m_nwp, "experiment": "nwp_only_mlp", "backbone": bb_name, "horizon": H,
         "base_mae": base["mae"], "gain_vs_base": (base["mae"] - m_nwp["mae"]) / base["mae"] * 100}
    save("nwp_only_mlp", bb_name, r)
print(f"  MAE={m_nwp['mae']:,.0f}")
del nwp_mlp; torch.cuda.empty_cache()

# ===================================================================
# PER-BACKBONE: Linear Fusion + Early-Fusion + SAPRA w/o Peak Loss
# ===================================================================
for bb_name in BACKBONES:
    print(f"\n{'='*50}")
    print(f"BACKBONE: {bb_name}")
    print(f"{'='*50}")
    seed_everything(42)
    ckpt = torch.load(str(TRUNGNAM_CKPT_DIR / f"{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"),
                      map_location=DEV, weights_only=True)
    kw = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"): kw["hidden_dim"] = v.shape[0]; break
    bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=tgt_idx, **kw)
    bb.load_state_dict(ckpt); bb.to(DEV).eval(); freeze_module(bb)
    yb_tr, yb_va, yb_te = precompute_backbone(bb)
    cds_tr = CachedDS(vals, tr_s, yb_tr); cds_va = CachedDS(vals, va_s, yb_va)
    cds_te = CachedDS(vals, te_s, yb_te)
    cld_tr = DataLoader(cds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    cld_va = DataLoader(cds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    cld_te = DataLoader(cds_te, batch_size=BATCH, shuffle=False, pin_memory=True)
    base = json.load(open(RESULT_DIR / f"scada_backbone_{bb_name}_h48.json"))
    base_mae = base["mae"]

    # --- Linear Fusion ---
    print("  [1/3] Linear Fusion...")
    seed_everything(42)
    class LinearFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = nn.Parameter(torch.tensor(0.5))
            self.beta = nn.Parameter(torch.tensor(0.5))
            self.bias = nn.Parameter(torch.zeros(1))
            self.nwp_mlp = nn.Sequential(nn.Linear(NWP_VARS_PER_STEP, 16), nn.SiLU(), nn.Linear(16, 2))
        def forward(self, x, yb):
            B, H2, T = yb.shape
            nwp_flat = x[:, -1, NWP_START:NWP_START + H2 * NWP_VARS_PER_STEP]
            nwg = nwp_flat.reshape(B, H2, NWP_VARS_PER_STEP)
            yn = torch.clamp(self.nwp_mlp(nwg.reshape(B*H2, NWP_VARS_PER_STEP)).reshape(B, H2, T), min=0)
            raw = self.alpha * yb + self.beta * yn + self.bias
            fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H2, HOUR_SIN_INDEX, HOUR_COS_INDEX)
            mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
            return SapraOutput(y_pred=(1-mn)*torch.relu(raw), y_raw=raw, gate=torch.zeros(B,1,1),
                               lambda_val=torch.zeros(B,1,T), amplitude=torch.zeros(B,1,T),
                               y_nwp=yn, m_night=mn)
    lf = LinearFusion().to(DEV)
    lf = train_adapter(lf, cld_tr, cld_va, peak, use_peak_loss=True)
    m = evaluate_cached(lf, cld_te)
    m["experiment"] = "linear_fusion"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save("linear_fusion", bb_name, m)
    print(f"    MAE={m['mae']:,.0f}  Gain={m['gain_vs_base']:+.1f}%")
    del lf; torch.cuda.empty_cache()

    # --- Early-fusion LSTM+NWP ---
    print("  [2/3] Early-fusion LSTM+NWP...")
    seed_everything(42)
    nwp_cols = H * NWP_VARS_PER_STEP
    vals_ef = np.concatenate([vals[:, :SCADA_COLS], vals[:, NWP_START:NWP_START + nwp_cols]], axis=1).astype(np.float32)
    ef_ds_tr = WindowDataset(vals_ef, tr_s, L, H, tgt_idx)
    ef_ds_va = WindowDataset(vals_ef, va_s, L, H, tgt_idx)
    ef_ds_te = WindowDataset(vals_ef, te_s, L, H, tgt_idx)
    ef_tr = DataLoader(ef_ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    ef_va = DataLoader(ef_ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    ef_te = DataLoader(ef_ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

    ef_bb = build_backbone(name="LSTM", lookback=L, horizon=H, input_dim=SCADA_COLS + nwp_cols,
                           target_indices=tgt_idx, hidden_dim=128, num_layers=2, dropout=0.1).to(DEV)
    opt = torch.optim.AdamW(ef_bb.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    best_loss, best_st, patience = float("inf"), None, 0
    for ep in range(1, 26):
        ef_bb.train()
        for x, y, _ in ef_tr: x, y = x.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True); (ef_bb(x)-y).abs().mean().backward(); torch.nn.utils.clip_grad_norm_(ef_bb.parameters(), 1.0); opt.step()
        ef_bb.eval(); tot_e, cnt = 0.0, 0
        with torch.no_grad():
            for x, y, _ in ef_va: x, y = x.to(DEV), y.to(DEV); tot_e += (ef_bb(x)-y).abs().sum().item(); cnt += y.numel()
        val = tot_e / max(cnt, 1); sch.step(val)
        if val < best_loss: best_loss, best_st, patience = val, clone_state_dict(ef_bb), 0
        else: patience += 1
    ef_bb.load_state_dict(best_st)
    m = evaluate_window(ef_bb, ef_te)
    m["experiment"] = "early_fusion_lstm_nwp"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save("early_fusion_lstm_nwp", bb_name, m)
    print(f"    MAE={m['mae']:,.0f}  Gain={m['gain_vs_base']:+.1f}%")
    del ef_bb, vals_ef; torch.cuda.empty_cache()

    # --- SAPRA w/o Peak Loss ---
    print("  [3/3] SAPRA w/o Peak Loss...")
    seed_everything(42)
    cfg = SapraConfig(horizon=H, target_dim=2, input_dim=SCADA_COLS + H * NWP_VARS_PER_STEP,
                      nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP, nwp_lead_times=H,
                      hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                      residual_scale=1.0, gate_bias_keep=0.3,
                      daily_hidden=64, nano_hidden=16, regime_hidden=48, dropout=0.1)
    ada = SapraAdapter(cfg).to(DEV)
    ada = train_adapter(ada, cld_tr, cld_va, peak, use_peak_loss=False)
    m = evaluate_cached(ada, cld_te)
    m["experiment"] = "sapra_no_peak_loss"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save("sapra_no_peak_loss", bb_name, m)
    print(f"    MAE={m['mae']:,.0f}  Gain={m['gain_vs_base']:+.1f}%")
    del ada; torch.cuda.empty_cache()

print(f"\n{'='*60}")
print("DONE — 6 backbones x 3 experiments + NWP MLP")
