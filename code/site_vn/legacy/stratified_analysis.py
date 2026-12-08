"""Stratified MAE analysis: NWP calibrator contribution by power decile."""
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import torch, numpy as np, json, time
from adapter.spara import SapraAdapter, SapraConfig, SapraOutput
from utils import *
from torch.utils.data import Dataset, DataLoader
from schema import (
    CHECKPOINT_DIR,
    DEFAULT_PEAK_CAPACITY,
    HOUR_COS_INDEX,
    HOUR_SIN_INDEX,
    MERGED_H168_PATH,
    NWP_GHI_INDEX,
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
BB = "LSTM"

# Load data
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
ckpt = torch.load(CHECKPOINT_DIR / "LSTM_Hybrid/LSTM_Hybrid_72_48_backbone_best.pt",
                   map_location=DEV, weights_only=True)
bb = build_backbone(name=BB, lookback=L, horizon=H, input_dim=SCADA_COLS, target_indices=TGT_IDX)
bb.load_state_dict(ckpt); bb.to(DEV).eval(); freeze_module(bb)

class CDS(Dataset):
    def __init__(self, vs, ss, yb): self.vals = vs; self.starts = ss; self.y_base = yb
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        return (torch.from_numpy(self.vals[s:s+L]),
                self.y_base[idx],
                torch.from_numpy(self.vals[s+L:s+L+H, :][:, TGT_IDX]))

yb_tr = torch.load(CHECKPOINT_DIR / "LSTM_Hybrid/LSTM_Hybrid_72_48_ybase_tr.pt",
                    map_location="cpu", weights_only=True)
yb_va = torch.load(CHECKPOINT_DIR / "LSTM_Hybrid/LSTM_Hybrid_72_48_ybase_va.pt",
                    map_location="cpu", weights_only=True)
yb_te = torch.load(CHECKPOINT_DIR / "LSTM_Hybrid/LSTM_Hybrid_72_48_ybase_te.pt",
                    map_location="cpu", weights_only=True)

tr_ldr = DataLoader(CDS(vals, tr_s, yb_tr), batch_size=16, shuffle=True, pin_memory=True)
va_ldr = DataLoader(CDS(vals, va_s, yb_va), batch_size=16, shuffle=False, pin_memory=True)
te_ldr = DataLoader(CDS(vals, te_s, yb_te), batch_size=16, shuffle=False, pin_memory=True)

cfg = SapraConfig(horizon=H, target_dim=2, input_dim=NWP_START + H * NWP_VARS,
                   nwp_start_col=NWP_START, nwp_vars_per_step=NWP_VARS, nwp_lead_times=H,
                   hour_sin_index=HOUR_SIN_INDEX, hour_cos_index=HOUR_COS_INDEX,
                   residual_scale=1.0, gate_bias_keep=0.3,
                   daily_hidden=64, nano_hidden=16, regime_hidden=32, dropout=0.1)

# Load Full SAPRA
full = SapraAdapter(cfg).to(DEV)
full.load_state_dict(torch.load(CHECKPOINT_DIR / "SAPRA/SAPRA_LSTM_72_48_adapter_best.pt",
                                 map_location=DEV, weights_only=True))
full.eval()

# Train no-NWP-calib variant
class NoNWPAda(torch.nn.Module):
    def __init__(self, b): super().__init__(); self.b = b
    def forward(self, x, yb):
        B, H, T = yb.shape; D = max(1, H // 24); P = 24
        nwp = self.b._extract_nwp(x)
        yn = nwp[:, :, NWP_GHI_INDEX:NWP_GHI_INDEX+1].expand(-1, -1, T) * 300.0
        zd = self.b._daily_context(nwp, yb, yn, x)
        gate = torch.sigmoid(self.b.gate_head(zd) + self.b.gate_bias)
        lam = torch.sigmoid(self.b.lambda_head(zd))
        amp = torch.nn.functional.softplus(self.b.amplitude_head(zd)) + 0.01
        rh = self.b._hourly_modulation(nwp, yb, yn, x)
        gh = gate.reshape(B, D, 1, 1).expand(-1, -1, P, -1).reshape(B, H, 1)
        lh = lam.reshape(B, D, 1, T).expand(-1, -1, P, -1).reshape(B, H, T)
        ah = amp.reshape(B, D, 1, T).expand(-1, -1, P, -1).reshape(B, H, T)
        dn = torch.sigmoid((nwp[:, :, NWP_GHI_INDEX:NWP_GHI_INDEX+1] - 50) / 10)
        sh = torch.maximum(torch.maximum(yb.abs(), yn.abs()), 0.04 * DEFAULT_PEAK_CAPACITY * dn)
        dh = 1.0 * ah * torch.tanh(rh) * sh
        Ec = lh * yb + (1 - lh) * yn + dh; yr = yb + gh * (Ec - yb)
        fh = future_hours_from_last_step(
            x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX
        )
        mn = ((fh >= 18) | (fh < 6)).float().unsqueeze(-1).to(DEV)
        yp = (1 - mn) * torch.relu(yr)
        return SapraOutput(y_pred=yp, y_raw=yr, gate=gate, lambda_val=lam,
                            amplitude=amp, y_nwp=yn, m_night=mn)

seed_everything(42)
base = SapraAdapter(cfg).to(DEV)
nocal = NoNWPAda(base)
opt = torch.optim.AdamW(nocal.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
best_mae, best_st, patience = float("inf"), None, 0
from spara_loss import spara_loss

print("Training w/o NWP calib...")
for ep in range(1, 51):
    nocal.train()
    for x, yb, y in tr_ldr:
        x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
        opt.zero_grad(set_to_none=True)
        out = nocal(x, yb)
        loss, _, _ = spara_loss(out.y_raw, y, yb, out.gate, x[:, :, :SCADA_COLS],
                                  Ppeak=DEFAULT_PEAK_CAPACITY, keep_prior_weight=0.01)
        loss.backward(); torch.nn.utils.clip_grad_norm_(nocal.parameters(), 1.0); opt.step()
    sch.step()
    nocal.eval(); tot_e, cnt = 0.0, 0
    with torch.no_grad():
        for x, yb, y in va_ldr:
            x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
            tot_e += (nocal(x, yb).y_pred - y).abs().sum().item(); cnt += y.numel()
    val = tot_e / max(cnt, 1)
    if val < best_mae: best_mae, best_st, patience = val, clone_state_dict(nocal), 0
    else: patience += 1
    if patience >= 8: break
    if ep == 1 or ep % 10 == 0: print(f"  Ep {ep:2d}  val={val:,.0f}")
nocal.load_state_dict(best_st); nocal.eval()

# Stratified MAE
print("Computing stratified MAE by power decile...")
all_y, all_pf, all_pn, all_pb, all_hour = [], [], [], [], []
for x, yb, y in te_ldr:
    x, yb, y = x.to(DEV), yb.to(DEV), y.to(DEV)
    all_y.append(y.cpu()); all_pf.append(full(x, yb).y_pred.cpu())
    all_pn.append(nocal(x, yb).y_pred.cpu()); all_pb.append(yb.cpu())
    all_hour.append(
        future_hours_from_last_step(
            x[:, :, :SCADA_COLS], H, HOUR_SIN_INDEX, HOUR_COS_INDEX
        ).cpu()
    )

ya = torch.cat(all_y); pf = torch.cat(all_pf); pn = torch.cat(all_pn); pb = torch.cat(all_pb)
hour_all = torch.cat(all_hour)
ac_y = ya[:, :, 0]; ac_pf = pf[:, :, 0]; ac_pn = pn[:, :, 0]; ac_pb = pb[:, :, 0]

# Day mask
day_mask = ~((hour_all >= 18) | (hour_all < 6))
ac_yd = ac_y[day_mask].flatten()
ac_pfd = ac_pf[day_mask].flatten()
ac_pnd = ac_pn[day_mask].flatten()
ac_pbd = ac_pb[day_mask].flatten()

deciles = np.percentile(ac_yd.numpy(), np.arange(0, 101, 10))
results = []
for i in range(10):
    lo, hi = deciles[i], deciles[i + 1]
    m = (ac_yd >= lo) & (ac_yd < hi)
    if m.sum() > 0:
        e_full = (ac_pfd[m] - ac_yd[m]).abs().mean().item()
        e_nocal = (ac_pnd[m] - ac_yd[m]).abs().mean().item()
        e_base = (ac_pbd[m] - ac_yd[m]).abs().mean().item()
        gain_full = (e_base - e_full) / e_base * 100 if e_base > 0 else 0
        gain_nocal = (e_base - e_nocal) / e_base * 100 if e_base > 0 else 0
        delta = (e_nocal - e_full) / e_full * 100 if e_full > 0 else 0
        results.append({
            "decile": i, "lo": int(lo), "hi": int(hi), "n": int(m.sum()),
            "base": int(e_base), "full": int(e_full), "nocal": int(e_nocal),
            "gain_full": round(gain_full, 1), "gain_nocal": round(gain_nocal, 1),
            "delta_pct": round(delta, 1)
        })

print(f"\nSTRATIFIED MAE — NWP Calibrator Contribution")
print(f"{'='*70}")
print(f"{'Decile':<8} {'Range':<18} {'N':>6} {'Base':>7} {'Full':>7} {'NoCal':>7} {'Delta%':>8}")
print(f"{'':->8} {'':->18} {'':->6} {'':->7} {'':->7} {'':->7} {'':->8}")
for r in results:
    bar = "#" * max(1, int(abs(r["delta_pct"]) / 2))
    print(f"D{r['decile']:<7} [{r['lo']:>5,}-{r['hi']:>5,}W] {r['n']:>6,} {r['base']:>7,} {r['full']:>7,} {r['nocal']:>7,} {r['delta_pct']:>+7.1f}% {bar}")

top3 = np.mean([r["delta_pct"] for r in results[-3:]])
bot7 = np.mean([r["delta_pct"] for r in results[:7]])
print(f"{'='*70}")
print(f"Top 3 deciles avg delta: {top3:+.1f}%")
print(f"Bottom 7 deciles avg delta: {bot7:+.1f}%")
json.dump(results, open(CHECKPOINT_DIR / "SAPRA/stratified_analysis.json", "w"), indent=2)
print("Saved")
