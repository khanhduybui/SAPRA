"""Automated 6-experiment ablation for SAPRA report.
Backbones: LSTM, TimeKAN | Horizon: H=48 | Lookback: L=72
Saves results to result/{experiment}_{backbone}_h48.json
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import build_backbone
from adapter.spara import SapraAdapter, SapraConfig, SapraOutput
from data import WindowDataset
from spara_loss import spara_loss
from utils import *
from schema import *

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "result"
DEV = resolve_device()

L, H = 72, 48
BATCH = 16
BACKBONES = ["LSTM", "TimeKAN"]
EXPERIMENTS = [
    "scada_backbone",
    "nwp_only_mlp",
    "linear_fusion",
    "early_fusion_lstm_nwp",
    "sapra_no_delta",
    "sapra_no_peak_loss",
]

# ---- Load data once ----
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
print(f"Train={len(tr_s)} Val={len(va_s)} Test={len(te_s)} Peak={peak:,.0f}W\n")

# ---- Helper: precompute backbone ----
@torch.no_grad()
def precompute_backbone(bb):
    bb.eval()
    out = {}
    for split, starts in [("tr", tr_s), ("va", va_s), ("te", te_s)]:
        ds = WindowDataset(vals, starts, L, H, tgt_idx)
        ld = DataLoader(ds, batch_size=128, shuffle=False, pin_memory=True)
        yb_list = [bb(x[:, :, :SCADA_COLS].to(DEV)).cpu() for x, _, _ in ld]
        out[split] = torch.cat(yb_list)
    return out["tr"], out["va"], out["te"]

# ---- Helper: train adapter ----
class CachedDS(Dataset):
    def __init__(self, vs, ss, yb): self.vals=vs; self.starts=ss; self.y_base=yb
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        x = self.vals[s:s+L]
        y = self.vals[s+L:s+L+H, :][:, tgt_idx]
        return torch.from_numpy(x), self.y_base[idx], torch.from_numpy(y)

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
                # w/o Peak Loss: use only L1 + night
                raw = out.y_raw
                y_pred = out.y_pred
                L_l1 = (y_pred - y).abs().mean() / peak_val
                fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
                mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
                L_night = (mn * (torch.relu(raw) / 1000.0) ** 2).sum() / (mn.sum() + 1e-6)
                loss = L_l1 + 0.05 * L_night
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
        sch.step()

        adapter.eval()
        tot_e, cnt = 0.0, 0
        with torch.no_grad():
            for x, yb, y in va_ldr:
                x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
                raw = adapter(x, yb).y_pred
                fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], raw.shape[1], HOUR_SIN_INDEX, HOUR_COS_INDEX)
                mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
                pred = torch.where(mn.bool(), torch.zeros_like(raw), torch.relu(raw))
                tot_e += (pred - y).abs().sum().item(); cnt += y.numel()
        val = tot_e / max(cnt, 1)
        if val < best_mae:
            best_mae, best_st, patience = val, clone_state_dict(adapter), 0
        else:
            patience += 1
            if patience >= early_stop:
                break
    adapter.load_state_dict(best_st)
    return adapter

@torch.no_grad()
def evaluate_model(model, te_ldr, is_backbone=False):
    """Evaluate any model on test set. model(x) or model(x, yb) depending on type."""
    all_y, all_pred, all_night = [], [], []
    for batch in te_ldr:
        if is_backbone:
            x, y, _ = batch
            x, y = x.to(DEV), y.to(DEV)
            pred = model(x[:, :, :SCADA_COLS])
        else:
            x, yb, y = batch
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
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay
    mae = err.abs().mean().item()
    r2 = 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12)
    nm = err.abs()[na].mean().item() if na.any() else 0.0
    dm = err.abs()[~na].mean().item() if (~na).any() else 0.0
    pt = torch.quantile(ay[ay > 0], 0.90)
    pm = err.abs()[ay > pt].mean().item() if (ay > pt).any() else 0.0
    return {"mae": mae, "r2": r2, "night_mae": nm, "day_mae": dm, "peak_mae": pm,
            "rmse": float(torch.sqrt((err**2).mean()))}


def save_result(name, backbone, data):
    path = RESULT_DIR / f"{name}_{backbone}_h48.json"
    json.dump(data, open(path, "w"), indent=2, default=float)
    print(f"  -> {path}")


# ============================================================
for bb_name in BACKBONES:
    seed_everything(42)
    print(f"\n{'='*60}")
    print(f"BACKBONE: {bb_name}")
    print(f"{'='*60}")

    # Load backbone checkpoint
    ckpt_path = ROOT / f"checkpoint/{bb_name}_Hybrid/{bb_name}_Hybrid_{L}_{H}_backbone_best.pt"
    if not ckpt_path.exists():
        print(f"  SKIP: no backbone checkpoint at {ckpt_path}")
        continue
    ckpt = torch.load(str(ckpt_path), map_location=DEV, weights_only=True)
    kw = {}
    for k, v in ckpt.items():
        if k.startswith("encoder.") and k.endswith(".weight"):
            kw["hidden_dim"] = v.shape[0]; break

    bb = build_backbone(name=bb_name, lookback=L, horizon=H, input_dim=SCADA_COLS,
                        target_indices=tgt_idx, **kw)
    bb.load_state_dict(ckpt); bb.to(DEV).eval(); freeze_module(bb)

    # Precompute backbone outputs (shared across SAPRA variants)
    yb_tr, yb_va, yb_te = precompute_backbone(bb)

    # Base dataloaders for backbone-only
    ds_tr = WindowDataset(vals, tr_s, L, H, tgt_idx)
    ds_va = WindowDataset(vals, va_s, L, H, tgt_idx)
    ds_te = WindowDataset(vals, te_s, L, H, tgt_idx)
    ld_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    ld_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    ld_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

    # Cached dataloaders for adapter variants
    cds_tr = CachedDS(vals, tr_s, yb_tr); cds_va = CachedDS(vals, va_s, yb_va)
    cds_te = CachedDS(vals, te_s, yb_te)
    cld_tr = DataLoader(cds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    cld_va = DataLoader(cds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    cld_te = DataLoader(cds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

    # -------------------------------------------------------
    # EXPERIMENT 1: SCADA Backbone (baseline)
    # -------------------------------------------------------
    print("\n[1/6] SCADA Backbone...")
    seed_everything(42)
    m = evaluate_model(bb, ld_te, is_backbone=True)
    m["experiment"] = "scada_backbone"; m["backbone"] = bb_name; m["horizon"] = H
    save_result("scada_backbone", bb_name, m)
    base_mae = m["mae"]
    print(f"  MAE={m['mae']:,.0f}  Peak={m['peak_mae']:,.0f}  Night={m['night_mae']:,.0f}  R2={m['r2']:.4f}")

    # -------------------------------------------------------
    # EXPERIMENT 2: NWP-only MLP
    # -------------------------------------------------------
    print("\n[2/6] NWP-only MLP...")
    seed_everything(42)
    class NwpOnlyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(H * NWP_VARS_PER_STEP, 128), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(64, H * 2),
            )
        def forward(self, x, yb=None):
            B = x.shape[0]
            nwp = x[:, -1, NWP_START:NWP_START + H * NWP_VARS_PER_STEP]
            out = self.net(nwp).reshape(B, H, 2)
            return SapraOutput(y_pred=out, y_raw=out, gate=torch.zeros(B,1,1),
                               lambda_val=torch.zeros(B,1,2), amplitude=torch.zeros(B,1,2),
                               y_nwp=torch.zeros(B,H,2), m_night=torch.zeros(B,H,1))
    nwp_mlp = NwpOnlyMLP().to(DEV)
    nwp_mlp = train_adapter(nwp_mlp, cld_tr, cld_va, peak, use_peak_loss=True)
    m = evaluate_model(nwp_mlp, cld_te)
    m["experiment"] = "nwp_only_mlp"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save_result("nwp_only_mlp", bb_name, m)
    print(f"  MAE={m['mae']:,.0f}  Gain vs base={m['gain_vs_base']:+.1f}%")

    # -------------------------------------------------------
    # EXPERIMENT 3: Linear Fusion (α·backbone + β·NWP + bias)
    # -------------------------------------------------------
    print("\n[3/6] Linear Fusion...")
    seed_everything(42)
    class LinearFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = nn.Parameter(torch.tensor(0.5))
            self.beta = nn.Parameter(torch.tensor(0.5))
            self.bias = nn.Parameter(torch.zeros(1))
            self.nwp_mlp = nn.Sequential(
                nn.Linear(NWP_VARS_PER_STEP, 16), nn.SiLU(), nn.Linear(16, 2),
            )
        def forward(self, x, yb):
            B, H, T = yb.shape
            nwp_flat = x[:, -1, NWP_START:NWP_START + H * NWP_VARS_PER_STEP]
            nwp_grid = nwp_flat.view(B, H, NWP_VARS_PER_STEP)
            yn = torch.clamp(self.nwp_mlp(nwp_grid.reshape(B*H, NWP_VARS_PER_STEP)).reshape(B, H, T), min=0)
            raw = self.alpha * yb + self.beta * yn + self.bias
            fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
            mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
            yp = (1 - mn) * torch.relu(raw)
            return SapraOutput(y_pred=yp, y_raw=raw, gate=torch.zeros(B,1,1),
                               lambda_val=torch.zeros(B,1,T), amplitude=torch.zeros(B,1,T),
                               y_nwp=yn, m_night=mn)
    lf = LinearFusion().to(DEV)
    lf = train_adapter(lf, cld_tr, cld_va, peak, use_peak_loss=True)
    m = evaluate_model(lf, cld_te)
    m["experiment"] = "linear_fusion"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save_result("linear_fusion", bb_name, m)
    print(f"  MAE={m['mae']:,.0f}  Gain vs base={m['gain_vs_base']:+.1f}%")

    # -------------------------------------------------------
    # EXPERIMENT 4: Early-fusion LSTM+NWP
    #    Concat NWP to SCADA input, train LSTM from scratch
    # -------------------------------------------------------
    print("\n[4/6] Early-fusion LSTM+NWP...")
    seed_everything(42)
    nwp_cols = H * NWP_VARS_PER_STEP
    vals_ef = np.concatenate([vals[:, :SCADA_COLS], vals[:, NWP_START:NWP_START + nwp_cols]], axis=1).astype(np.float32)
    ef_input_dim = SCADA_COLS + nwp_cols

    ef_bb = build_backbone(name="LSTM", lookback=L, horizon=H, input_dim=ef_input_dim,
                           target_indices=tgt_idx, hidden_dim=128, num_layers=2, dropout=0.1).to(DEV)

    # Train early-fusion backbone from scratch
    ef_ds_tr = WindowDataset(vals_ef, tr_s, L, H, tgt_idx)
    ef_ds_va = WindowDataset(vals_ef, va_s, L, H, tgt_idx)
    ef_ds_te = WindowDataset(vals_ef, te_s, L, H, tgt_idx)
    ef_ld_tr = DataLoader(ef_ds_tr, batch_size=BATCH, shuffle=True, pin_memory=True)
    ef_ld_va = DataLoader(ef_ds_va, batch_size=BATCH, shuffle=False, pin_memory=True)
    ef_ld_te = DataLoader(ef_ds_te, batch_size=BATCH, shuffle=False, pin_memory=True)

    opt = torch.optim.AdamW(ef_bb.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    best_loss, best_st, patience = float("inf"), None, 0
    for ep in range(1, 26):
        ef_bb.train()
        for x, y, _ in ef_ld_tr:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad(set_to_none=True)
            loss = (ef_bb(x) - y).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ef_bb.parameters(), 1.0)
            opt.step()
        ef_bb.eval()
        tot_e, cnt = 0.0, 0
        with torch.no_grad():
            for x, y, _ in ef_ld_va:
                x, y = x.to(DEV), y.to(DEV)
                tot_e += (ef_bb(x) - y).abs().sum().item(); cnt += y.numel()
        val = tot_e / max(cnt, 1)
        sch.step(val)
        if val < best_loss: best_loss, best_st, patience = val, clone_state_dict(ef_bb), 0
        else: patience += 1
    ef_bb.load_state_dict(best_st); ef_bb.eval(); freeze_module(ef_bb)

    all_y, all_pred, all_night = [], [], []
    for x, y, _ in ef_ld_te:
        x, y = x.to(DEV), y.to(DEV)
        pred = ef_bb(x)
        all_y.append(y.cpu()); all_pred.append(pred.cpu())
        night = per_step_night_mask(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX).bool()
        all_night.append(night[:, :, 0].cpu())
    ya = torch.cat(all_y); pa = torch.cat(all_pred); na = torch.cat(all_night)
    ay, ap = ya[:, :, 0], pa[:, :, 0]; err = ap - ay
    m = {"mae": err.abs().mean().item(),
         "r2": 1.0 - (err**2).sum() / max(((ay - ay.mean())**2).sum(), 1e-12),
         "night_mae": err.abs()[na].mean().item() if na.any() else 0,
         "day_mae": err.abs()[~na].mean().item() if (~na).any() else 0,
         "peak_mae": err.abs()[ay > torch.quantile(ay[ay > 0], 0.90)].mean().item() if (ay > 0).any() else 0,
         "rmse": float(torch.sqrt((err**2).mean()))}
    m["experiment"] = "early_fusion_lstm_nwp"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save_result("early_fusion_lstm_nwp", bb_name, m)
    print(f"  MAE={m['mae']:,.0f}  Gain vs base={m['gain_vs_base']:+.1f}%")
    del ef_bb, vals_ef; torch.cuda.empty_cache()

    # -------------------------------------------------------
    # EXPERIMENT 5: SAPRA w/o δ_h (no residual correction)
    # -------------------------------------------------------
    print("\n[5/6] SAPRA w/o delta_h...")
    seed_everything(42)
    class NoDeltaAda(nn.Module):
        def __init__(self, base_adapter):
            super().__init__(); self.b = base_adapter
        def forward(self, x, yb):
            B, H, T = yb.shape; D = max(1, H // 24); P = 24
            nwp = self.b._extract_nwp(x); yn = self.b._calibrate_nwp(nwp)
            zd = self.b._daily_context(nwp, yb, yn, x)
            gate = torch.sigmoid(self.b.gate_head(zd) + self.b.gate_bias)
            lam = torch.sigmoid(self.b.lambda_head(zd))
            # delta_h = 0 (no residual)
            gh = gate.reshape(B, D, 1, 1).expand(-1, -1, P, -1).reshape(B, H, 1)
            lh = lam.reshape(B, D, 1, T).expand(-1, -1, P, -1).reshape(B, H, T)
            Ec = lh * yb + (1 - lh) * yn  # no delta
            yr = yb + gh * (Ec - yb)
            fh = future_hours_from_last_step(x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX)
            mn = ((fh >= 18.0) | (fh < 6.0)).float().unsqueeze(-1).to(DEV)
            yp = (1 - mn) * torch.relu(yr)
            return SapraOutput(y_pred=yp, y_raw=yr, gate=gate, lambda_val=lam,
                               amplitude=torch.zeros(B,D,T), y_nwp=yn, m_night=mn)

    cfg_sapra = SapraConfig(horizon=H, target_dim=2, input_dim=SCADA_COLS + H * NWP_VARS_PER_STEP,
                            nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP, nwp_lead_times=H,
                            hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                            residual_scale=1.0, gate_bias_keep=0.3,
                            daily_hidden=64, nano_hidden=16, regime_hidden=48, dropout=0.1)
    base_ada = SapraAdapter(cfg_sapra).to(DEV)
    no_delta = NoDeltaAda(base_ada).to(DEV)
    no_delta = train_adapter(no_delta, cld_tr, cld_va, peak, use_peak_loss=True)
    m = evaluate_model(no_delta, cld_te)
    m["experiment"] = "sapra_no_delta"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save_result("sapra_no_delta", bb_name, m)
    print(f"  MAE={m['mae']:,.0f}  Gain vs base={m['gain_vs_base']:+.1f}%")
    del base_ada, no_delta; torch.cuda.empty_cache()

    # -------------------------------------------------------
    # EXPERIMENT 6: SAPRA w/o Peak Loss (L1 only, no pinball)
    # -------------------------------------------------------
    print("\n[6/6] SAPRA w/o Peak Loss...")
    seed_everything(42)
    cfg_sapra2 = SapraConfig(horizon=H, target_dim=2, input_dim=SCADA_COLS + H * NWP_VARS_PER_STEP,
                             nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS_PER_STEP, nwp_lead_times=H,
                             hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                             residual_scale=1.0, gate_bias_keep=0.3,
                             daily_hidden=64, nano_hidden=16, regime_hidden=48, dropout=0.1)
    sapra_nopl = SapraAdapter(cfg_sapra2).to(DEV)
    sapra_nopl = train_adapter(sapra_nopl, cld_tr, cld_va, peak, use_peak_loss=False)
    m = evaluate_model(sapra_nopl, cld_te)
    m["experiment"] = "sapra_no_peak_loss"; m["backbone"] = bb_name; m["horizon"] = H
    m["base_mae"] = base_mae; m["gain_vs_base"] = (base_mae - m["mae"]) / base_mae * 100
    save_result("sapra_no_peak_loss", bb_name, m)
    print(f"  MAE={m['mae']:,.0f}  Gain vs base={m['gain_vs_base']:+.1f}%")
    del sapra_nopl; torch.cuda.empty_cache()

print(f"\n{'='*60}")
print("ALL 6 EXPERIMENTS COMPLETE")
print(f"Results saved to {RESULT_DIR}/")
print(f"{'='*60}")
