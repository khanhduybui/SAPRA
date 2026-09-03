"""SAPRA Ablation v2: Knock-out on LSTM H=48. Skips Full SAPRA (uses saved ckpt)."""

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
from spara_loss import spara_loss
from utils import *
from schema import (
    TRUNGNAM_CKPT_DIR,
    DEFAULT_PEAK_CAPACITY,
    HOUR_COS_INDEX,
    HOUR_SIN_INDEX,
    MERGED_H168_PATH,
    MONTH_COS_INDEX,
    MONTH_SIN_INDEX,
    NWP_CLOUD_INDEX,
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

CKPT_DIR = TRUNGNAM_CKPT_DIR
DEV = resolve_device()
L, H = 72, 48
BATCH = 16
BB = "LSTM"

# --- Data ---
import pandas as pd
CSV = MERGED_H168_PATH
df = pd.read_csv(CSV, parse_dates=["timestamp"])
ts_all = df["timestamp"]
df = drop_auxiliary_columns(df)
df = df.replace([np.inf, -np.inf], np.nan)
_keep = df.notna().all(axis=1)
df = df[_keep].reset_index(drop=True)
TS = ts_all[_keep].reset_index(drop=True).to_numpy()
cols = list(df.columns)
vals_raw = df.to_numpy(dtype=np.float32)
NWP_VARS = NWP_VARS_PER_STEP
vals = vars_first_nwp_to_lead_major(vals_raw, H, NWP_LEADS_H168)
TGT_IDX = resolve_target_indices(cols)
tr_s, va_s, te_s = year_split_starts(len(df), L, H)
peak = float(np.nanmax(vals[:tr_s[-1]+L+H, TGT_IDX]))
SITE_LAT, SITE_LON, SITE_UTC = 11.64, 108.94, 7.0
NM = {k: night_masks_for_windows(DEFAULT_NIGHT_RULE, TS, ss, L, H,
                                SITE_LAT, SITE_LON, SITE_UTC)
      for k, ss in (("tr", tr_s), ("va", va_s), ("te", te_s))}

class CDS(Dataset):
    def __init__(self, vs, ss, yb, nm): self.vals=vs; self.starts=ss; self.y_base=yb; self.nm=nm
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        s = int(self.starts[idx])
        return (torch.from_numpy(self.vals[s:s+L]), self.y_base[idx],
                torch.from_numpy(self.vals[s+L:s+L+H,:][:,TGT_IDX]),
                torch.from_numpy(self.nm[idx]))

# Load backbone + y_base
ckpt = torch.load(str(CKPT_DIR/f"{BB}_Hybrid/{BB}_Hybrid_{L}_{H}_backbone_best.pt"), map_location=DEV, weights_only=True)
kw = {}
for k,v in ckpt.items():
    if k.startswith("encoder.") and k.endswith(".weight"): kw["hidden_dim"]=v.shape[0]; break
bb = build_backbone(name=BB,lookback=L,horizon=H,input_dim=SCADA_COLS,target_indices=TGT_IDX,**kw)
bb.load_state_dict(ckpt); bb.to(DEV).eval(); freeze_module(bb)

base_dir = CKPT_DIR / f"{BB}_Hybrid"
yb_tr = torch.load(str(base_dir/f"{BB}_Hybrid_{L}_{H}_ybase_tr.pt"), map_location="cpu", weights_only=True)
yb_va = torch.load(str(base_dir/f"{BB}_Hybrid_{L}_{H}_ybase_va.pt"), map_location="cpu", weights_only=True)
yb_te = torch.load(str(base_dir/f"{BB}_Hybrid_{L}_{H}_ybase_te.pt"), map_location="cpu", weights_only=True)

tr_ldr = DataLoader(CDS(vals, tr_s, yb_tr, NM["tr"]), batch_size=BATCH, shuffle=True, pin_memory=True)
va_ldr = DataLoader(CDS(vals, va_s, yb_va, NM["va"]), batch_size=BATCH, shuffle=False, pin_memory=True)
te_ldr = DataLoader(CDS(vals, te_s, yb_te, NM["te"]), batch_size=BATCH, shuffle=False, pin_memory=True)

# Base metrics
yb_all, y_all = [], []
for _,yb,y,_nm in te_ldr: yb_all.append(yb); y_all.append(y)
yb_a = torch.cat(yb_all); y_a = torch.cat(y_all)
base_mae = float((yb_a[:,:,0]-y_a[:,:,0]).abs().mean())
peak_t = torch.quantile(y_a[:,:,0][y_a[:,:,0]>0],0.90)
base_peak = float((yb_a[:,:,0][y_a[:,:,0]>peak_t]-y_a[:,:,0][y_a[:,:,0]>peak_t]).abs().mean())

# Load Full SAPRA
full_ckpt = torch.load(str(CKPT_DIR/"SAPRA"/f"SAPRA_{BB}_{L}_{H}_adapter_best.pt"), map_location=DEV, weights_only=True)
cfg_full = SapraConfig(horizon=H,target_dim=2,input_dim=NWP_START+H*NWP_VARS,
                         nwp_start_col=NWP_START,nwp_vars_per_step=NWP_VARS,nwp_lead_times=H,
                         hour_sin_index=HOUR_SIN_INDEX,hour_cos_index=HOUR_COS_INDEX,
                         residual_scale=1.0,gate_bias_keep=0.3,
                         daily_hidden=64,nano_hidden=16,regime_hidden=32,dropout=0.1)
full_ada = SapraAdapter(cfg_full).to(DEV)
full_ada.load_state_dict(full_ckpt); full_ada.eval()

def metrics(adapter):
    adapter.eval(); all_y,all_pred,all_night=[],[],[]
    for x,yb,y,nm in te_ldr:
        x,yb,y,nm=x.to(DEV),yb.to(DEV),y.to(DEV),nm.to(DEV)
        out=adapter(x,yb,nm)
        all_y.append(y.cpu()); all_pred.append(out.y_pred.cpu())
        all_night.append(nm[:,:,0].bool().cpu())
    ya=torch.cat(all_y); pa=torch.cat(all_pred); na=torch.cat(all_night)
    ac_y,ac_p=ya[:,:,0],pa[:,:,0]; err=ac_p-ac_y
    return {"mae":float(err.abs().mean()),
            "r2":float(1.0-(err**2).sum()/max(((ac_y-ac_y.mean())**2).sum(),1e-12)),
            "night_mae":float(err.abs()[na].mean()) if na.any() else 0,
            "peak_mae":float(err.abs()[ac_y>peak_t].mean()) if (ac_y>peak_t).any() else 0}

full_m = metrics(full_ada)
full_gain = (base_mae-full_m["mae"])/base_mae*100
full_pg = (base_peak-full_m["peak_mae"])/base_peak*100
print(f"Full SAPRA: MAE={full_m['mae']:,.0f} Gain={full_gain:+.1f}% Peak={full_m['peak_mae']:,.0f} ({full_pg:+.1f}%) Night={full_m['night_mae']:,.0f} R2={full_m['r2']:.4f}")

# --- Variant training ---
def make_base():
    cfg = SapraConfig(horizon=H,target_dim=2,input_dim=NWP_START+H*NWP_VARS,
                       nwp_start_col=NWP_START,nwp_vars_per_step=NWP_VARS,nwp_lead_times=H,
                       hour_sin_index=HOUR_SIN_INDEX,hour_cos_index=HOUR_COS_INDEX,
                       residual_scale=1.0,gate_bias_keep=0.3,
                       daily_hidden=64,nano_hidden=16,regime_hidden=32,dropout=0.1)
    return SapraAdapter(cfg).to(DEV)

def train_one(name, adapter, epochs=50, early_stop=8):
    print(f"  {name}...", end=" ", flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_mae, best_st, patience = float("inf"), None, 0
    for ep in range(1, epochs+1):
        adapter.train()
        for x, yb, y, nm in tr_ldr:
            x,yb,y,nm=x.to(DEV),yb.to(DEV),y.to(DEV),nm.to(DEV)
            opt.zero_grad(set_to_none=True)
            out=adapter(x,yb,nm)
            loss,_,_ = spara_loss(out.y_raw,y,yb,out.gate,x[:,:,:SCADA_COLS],Ppeak=float(peak),keep_prior_weight=0.01,night_mask=nm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0)
            opt.step()
        sch.step()
        adapter.eval(); tot_e,cnt=0.0,0
        with torch.no_grad():
            for x,yb,y,nm in va_ldr:
                x,yb,y,nm=x.to(DEV),yb.to(DEV),y.to(DEV),nm.to(DEV)
                tot_e+=(adapter(x,yb,nm).y_pred-y).abs().sum().item(); cnt+=y.numel()
        val=tot_e/max(cnt,1)
        if val<best_mae: best_mae,best_st,patience=val,clone_state_dict(adapter),0
        else:
            patience+=1
            if patience>=early_stop: break
    adapter.load_state_dict(best_st)
    m = metrics(adapter)
    gain = (base_mae-m["mae"])/base_mae*100
    pg = (base_peak-m["peak_mae"])/base_peak*100
    print(f"MAE={m['mae']:,.0f} Gain={gain:+.1f}% Peak={m['peak_mae']:,.0f}({pg:+.1f}%) Night={m['night_mae']:,.0f}")
    torch.cuda.empty_cache()
    return {**m, "gain":gain, "peak_gain":pg}

# --- Knock-out variants (6 only) ---
results = {"Backbone only": {"mae":base_mae,"peak_mae":base_peak,"night_mae":0,"r2":0,"gain":0,"peak_gain":0},
           "Full SAPRA": {**full_m,"gain":full_gain,"peak_gain":full_pg}}

# 1. w/o gating: gate=1
class NoGateAda(nn.Module):
    def __init__(self,b): super().__init__(); self.b=b
    def forward(self,x,yb,night_mask=None):
        B,H,T=yb.shape; D=max(1,H//24); P=24
        nwp=self.b._extract_nwp(x); yn=self.b._calibrate_nwp(nwp)
        zd=self.b._daily_context(nwp,yb,yn,x)
        lam=torch.sigmoid(self.b.lambda_head(zd))
        amp=F.softplus(self.b.amplitude_head(zd))+0.01
        rh=self.b._hourly_modulation(nwp,yb,yn,x)
        lam_h=lam.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        amp_h=amp.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        dn=torch.sigmoid((nwp[:,:,NWP_GHI_INDEX:NWP_GHI_INDEX+1]-50)/10)
        sh=torch.maximum(torch.maximum(yb.abs(),yn.abs()),0.04*DEFAULT_PEAK_CAPACITY*dn)
        dh=1.0*amp_h*torch.tanh(rh)*sh
        Ec=lam_h*yb+(1-lam_h)*yn+dh
        yr=yb+1.0*(Ec-yb)  # gate=1 always
        fh=future_hours_from_last_step(x[:,:,:SCADA_COLS],H,HOUR_SIN_INDEX,HOUR_COS_INDEX)
        mn=(night_mask.float().to(DEV) if night_mask is not None
            else ((fh>=18)|(fh<6)).float().unsqueeze(-1).to(DEV))
        yp=(1-mn)*torch.relu(yr)
        return SapraOutput(y_pred=yp,y_raw=yr,gate=torch.ones(B,D,1,device=DEV),lambda_val=lam,amplitude=amp,y_nwp=yn,m_night=mn)

seed_everything(42); results["w/o gating"] = train_one("w/o gating", NoGateAda(make_base()))

# 2. w/o lambda: fixed 0.5
class NoLamAda(nn.Module):
    def __init__(self,b): super().__init__(); self.b=b
    def forward(self,x,yb,night_mask=None):
        B,H,T=yb.shape; D=max(1,H//24); P=24
        nwp=self.b._extract_nwp(x); yn=self.b._calibrate_nwp(nwp)
        zd=self.b._daily_context(nwp,yb,yn,x)
        gate=torch.sigmoid(self.b.gate_head(zd)+self.b.gate_bias)
        lam=0.5*torch.ones(B,D,T,device=DEV)
        amp=F.softplus(self.b.amplitude_head(zd))+0.01
        rh=self.b._hourly_modulation(nwp,yb,yn,x)
        gh=gate.reshape(B,D,1,1).expand(-1,-1,P,-1).reshape(B,H,1)
        lh=lam.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        ah=amp.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        dn=torch.sigmoid((nwp[:,:,NWP_GHI_INDEX:NWP_GHI_INDEX+1]-50)/10)
        sh=torch.maximum(torch.maximum(yb.abs(),yn.abs()),0.04*DEFAULT_PEAK_CAPACITY*dn)
        dh=1.0*ah*torch.tanh(rh)*sh
        Ec=lh*yb+(1-lh)*yn+dh
        yr=yb+gh*(Ec-yb)
        fh=future_hours_from_last_step(x[:,:,:SCADA_COLS],H,HOUR_SIN_INDEX,HOUR_COS_INDEX)
        mn=(night_mask.float().to(DEV) if night_mask is not None
            else ((fh>=18)|(fh<6)).float().unsqueeze(-1).to(DEV))
        yp=(1-mn)*torch.relu(yr)
        return SapraOutput(y_pred=yp,y_raw=yr,gate=gate,lambda_val=lam,amplitude=amp,y_nwp=yn,m_night=mn)

seed_everything(42); results["w/o lambda"] = train_one("w/o lambda", NoLamAda(make_base()))

# 3. w/o delta_h
class NoDeltaAda(nn.Module):
    def __init__(self,b): super().__init__(); self.b=b
    def forward(self,x,yb,night_mask=None):
        B,H,T=yb.shape; D=max(1,H//24); P=24
        nwp=self.b._extract_nwp(x); yn=self.b._calibrate_nwp(nwp)
        zd=self.b._daily_context(nwp,yb,yn,x)
        gate=torch.sigmoid(self.b.gate_head(zd)+self.b.gate_bias)
        lam=torch.sigmoid(self.b.lambda_head(zd))
        gh=gate.reshape(B,D,1,1).expand(-1,-1,P,-1).reshape(B,H,1)
        lh=lam.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        Ec=lh*yb+(1-lh)*yn  # no delta
        yr=yb+gh*(Ec-yb)
        fh=future_hours_from_last_step(x[:,:,:SCADA_COLS],H,HOUR_SIN_INDEX,HOUR_COS_INDEX)
        mn=(night_mask.float().to(DEV) if night_mask is not None
            else ((fh>=18)|(fh<6)).float().unsqueeze(-1).to(DEV))
        yp=(1-mn)*torch.relu(yr)
        return SapraOutput(y_pred=yp,y_raw=yr,gate=gate,lambda_val=lam,amplitude=torch.zeros(B,D,T,device=DEV),y_nwp=yn,m_night=mn)

seed_everything(42); results["w/o delta_h"] = train_one("w/o delta_h", NoDeltaAda(make_base()))

# 4. Hour-level gate
seed_everything(42)
class HrGateAda(nn.Module):
    def __init__(self,b):
        super().__init__(); self.b=b
        self.hour_gate = nn.Linear(3, 1)  # trained per-hour gate
    def forward(self,x,yb,night_mask=None):
        B,H,T=yb.shape; D=max(1,H//24); P=24
        nwp=self.b._extract_nwp(x); yn=self.b._calibrate_nwp(nwp)
        zd=self.b._daily_context(nwp,yb,yn,x)
        lam=torch.sigmoid(self.b.lambda_head(zd))
        amp=F.softplus(self.b.amplitude_head(zd))+0.01
        rh=self.b._hourly_modulation(nwp,yb,yn,x)
        # Per-hour gate: simple linear on hourly features
        hf=torch.cat([nwp[:,:,[NWP_GHI_INDEX]]/1000.0,nwp[:,:,[NWP_CLOUD_INDEX]]/100.0,(yb-yn).abs().mean(-1,keepdim=True)/DEFAULT_PEAK_CAPACITY],dim=-1)
        gh=torch.sigmoid(self.hour_gate(hf))
        lh=lam.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        ah=amp.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        dn=torch.sigmoid((nwp[:,:,NWP_GHI_INDEX:NWP_GHI_INDEX+1]-50)/10)
        sh=torch.maximum(torch.maximum(yb.abs(),yn.abs()),0.04*DEFAULT_PEAK_CAPACITY*dn)
        dh=1.0*ah*torch.tanh(rh)*sh
        Ec=lh*yb+(1-lh)*yn+dh
        yr=yb+gh*(Ec-yb)
        fh=future_hours_from_last_step(x[:,:,:SCADA_COLS],H,HOUR_SIN_INDEX,HOUR_COS_INDEX)
        mn=(night_mask.float().to(DEV) if night_mask is not None
            else ((fh>=18)|(fh<6)).float().unsqueeze(-1).to(DEV))
        yp=(1-mn)*torch.relu(yr)
        return SapraOutput(y_pred=yp,y_raw=yr,gate=gh.mean(1,keepdim=True).unsqueeze(-1),lambda_val=lam,amplitude=amp,y_nwp=yn,m_night=mn)

results["Hour-level gate"] = train_one("Hour-level gate", HrGateAda(make_base()).to(DEV))

# 5. w/o NWP calibration
seed_everything(42)
class NoNWPAda(nn.Module):
    def __init__(self,b): super().__init__(); self.b=b
    def forward(self,x,yb,night_mask=None):
        B,H,T=yb.shape; D=max(1,H//24); P=24
        nwp=self.b._extract_nwp(x)
        yn=nwp[:,:,NWP_GHI_INDEX:NWP_GHI_INDEX+1].expand(-1,-1,T)*300.0
        zd=self.b._daily_context(nwp,yb,yn,x)
        gate=torch.sigmoid(self.b.gate_head(zd)+self.b.gate_bias)
        lam=torch.sigmoid(self.b.lambda_head(zd))
        amp=F.softplus(self.b.amplitude_head(zd))+0.01
        rh=self.b._hourly_modulation(nwp,yb,yn,x)
        gh=gate.reshape(B,D,1,1).expand(-1,-1,P,-1).reshape(B,H,1)
        lh=lam.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        ah=amp.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        dn=torch.sigmoid((nwp[:,:,NWP_GHI_INDEX:NWP_GHI_INDEX+1]-50)/10)
        sh=torch.maximum(torch.maximum(yb.abs(),yn.abs()),0.04*DEFAULT_PEAK_CAPACITY*dn)
        dh=1.0*ah*torch.tanh(rh)*sh
        Ec=lh*yb+(1-lh)*yn+dh
        yr=yb+gh*(Ec-yb)
        fh=future_hours_from_last_step(x[:,:,:SCADA_COLS],H,HOUR_SIN_INDEX,HOUR_COS_INDEX)
        mn=(night_mask.float().to(DEV) if night_mask is not None
            else ((fh>=18)|(fh<6)).float().unsqueeze(-1).to(DEV))
        yp=(1-mn)*torch.relu(yr)
        return SapraOutput(y_pred=yp,y_raw=yr,gate=gate,lambda_val=lam,amplitude=amp,y_nwp=yn,m_night=mn)

results["w/o NWP calib"] = train_one("w/o NWP calib", NoNWPAda(make_base()))

# 6. w/o regime embed
seed_everything(42)
class NoRegAda(nn.Module):
    def __init__(self,b): super().__init__(); self.b=b
    def forward(self,x,yb,night_mask=None):
        B,H,T=yb.shape; D=max(1,H//24); P=24
        nwp=self.b._extract_nwp(x); yn=self.b._calibrate_nwp(nwp)
        nwp_d=nwp.reshape(B,D,24,13); yb_d=yb.reshape(B,D,24,T); yn_d=yn.reshape(B,D,24,T)
        ghi=nwp_d[:,:,:,0]; cloud=nwp_d[:,:,:,7]; temp=nwp_d[:,:,:,4]; precip=nwp_d[:,:,:,11]
        ns=torch.stack([ghi.mean(-1)/1000,ghi.std(-1)/1000,cloud.mean(-1)/100,cloud.max(-1).values/100,temp.mean(-1)/50,precip.max(-1).values.clamp(0,50)/50],dim=-1)
        dis=(yb_d-yn_d).abs().mean(-1).mean(-1,keepdim=True)/DEFAULT_PEAK_CAPACITY
        md=(yb_d-yn_d).abs().max(-1).values.max(-1).values.unsqueeze(-1)/DEFAULT_PEAK_CAPACITY
        ybf=yb_d.reshape(B,D,-1); ynf=yn_d.reshape(B,D,-1)
        corr=((ybf-ybf.mean(-1,keepdim=True))*(ynf-ynf.mean(-1,keepdim=True))).mean(-1,keepdim=True)/(ybf.std(-1,keepdim=True).clamp_min(1)*ynf.std(-1,keepdim=True).clamp_min(1)+1e-6)
        # No regime, use 4 zeros
        z_raw=torch.cat([ns,dis,md,corr,torch.zeros(B,D,8,device=DEV),
                          x[:,-1,25:26].unsqueeze(1).expand(-1,D,-1),x[:,-1,26:27].unsqueeze(1).expand(-1,D,-1),
                          x[:,-1,MONTH_SIN_INDEX:MONTH_SIN_INDEX+1].unsqueeze(1).expand(-1,D,-1),x[:,-1,MONTH_COS_INDEX:MONTH_COS_INDEX+1].unsqueeze(1).expand(-1,D,-1),
                          torch.arange(D,device=DEV).float().view(1,D,1).expand(B,-1,-1)/max(D,1)],dim=-1)
        zd=self.b.daily_encoder(z_raw)
        gate=torch.sigmoid(self.b.gate_head(zd)+self.b.gate_bias)
        lam=torch.sigmoid(self.b.lambda_head(zd))
        amp=F.softplus(self.b.amplitude_head(zd))+0.01
        rh=self.b._hourly_modulation(nwp,yb,yn,x)
        gh=gate.reshape(B,D,1,1).expand(-1,-1,P,-1).reshape(B,H,1)
        lh=lam.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        ah=amp.reshape(B,D,1,T).expand(-1,-1,P,-1).reshape(B,H,T)
        dn=torch.sigmoid((nwp[:,:,NWP_GHI_INDEX:NWP_GHI_INDEX+1]-50)/10)
        sh=torch.maximum(torch.maximum(yb.abs(),yn.abs()),0.04*DEFAULT_PEAK_CAPACITY*dn)
        dh=1.0*ah*torch.tanh(rh)*sh
        Ec=lh*yb+(1-lh)*yn+dh
        yr=yb+gh*(Ec-yb)
        fh=future_hours_from_last_step(x[:,:,:SCADA_COLS],H,HOUR_SIN_INDEX,HOUR_COS_INDEX)
        mn=(night_mask.float().to(DEV) if night_mask is not None
            else ((fh>=18)|(fh<6)).float().unsqueeze(-1).to(DEV))
        yp=(1-mn)*torch.relu(yr)
        return SapraOutput(y_pred=yp,y_raw=yr,gate=gate,lambda_val=lam,amplitude=amp,y_nwp=yn,m_night=mn)

results["w/o regime"] = train_one("w/o regime", NoRegAda(make_base()))

# --- Summary ---
print(f"\n{'='*85}")
print(f"ABLATION — {BB} L={L} H={H}")
print(f"{'='*85}")
print(f"{'Variant':<22} {'MAE':>8} {'Gain%':>8} {'Peak':>8} {'Peak%':>8} {'Night':>8} {'R2':>7}")
print(f"{'':->22} {'':->8} {'':->8} {'':->8} {'':->8} {'':->8} {'':->7}")
for n,r in results.items():
    print(f"{n:<22} {r['mae']:>8,.0f} {r.get('gain',0):>+7.1f}% {r['peak_mae']:>8,.0f} {r.get('peak_gain',0):>+7.1f}% {r['night_mae']:>8,.0f} {r['r2']:>7.4f}")
print(f"{'='*85}")

json.dump({k:{kk:float(vv) if not isinstance(vv,str) else vv for kk,vv in v.items()} for k,v in results.items()},
          open(CKPT_DIR / "SAPRA/ablation_results.json","w"), indent=2)
print("Saved")
