"""SAPRA training for the DKASC / Alice Springs experiment.

Isolated from the Trung Nam train.py so the shared schema stays untouched. Key
differences encoded in the DKASC profile below:
  - 16 SCADA feature cols (vs 29), single AC target -> target_dim=1
  - NWP only exists 2021+, so the backbone (SCADA-only) trains on the full
    2015-2022 history while the adapter (NWP-dependent) trains on 2021-2022.
  - date-based chronological split (vs the 8760-hour year boundary).

Usage:
    py code/train_dkasc.py --backbone LSTM --horizon 24
    py code/train_dkasc.py --all-backbones --horizon 24
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapter.spara import SapraAdapter, SapraConfig
from backbones import build_backbone
from schema import (
    DKASC_CKPT_DIR as CHECKPOINT_DIR,
    DKASC_DATA_DIR as DATASET_DIR,
    NWP_VARS_PER_STEP,
    vars_first_nwp_to_lead_major,
)
from spara_loss import spara_loss
from utils import (
    clone_state_dict,
    comparison_metrics,
    freeze_module,
    resolve_device,
    seed_everything,
    DEFAULT_NIGHT_RULE,
    night_masks_for_windows,
)

# ---------------------------------------------------------------- DKASC profile
SCADA_COLS = 16
TARGET_INDEX = 8            # site_AC_mean
REGIME_RAD_INDICES = (0, 1, 4)   # GHI_mean, GHI_max, Diffuse_mean
HOUR_SIN_IDX, HOUR_COS_IDX = 12, 13
MONTH_SIN_IDX, MONTH_COS_IDX = 14, 15

MAIN_SCADA_PATH = DATASET_DIR / "main_dataset_dkasc.csv"
MERGED = {  # horizon tier -> (path, full_leads, storage)
    24: (DATASET_DIR / "merged_dkasc.csv", 24, "leads_first"),
    168: (DATASET_DIR / "merged_dkasc_h168.csv", 168, "vars_first"),
    336: (DATASET_DIR / "merged_dkasc_h336.csv", 336, "vars_first"),
}

# Chronological split by the forecast target's year
BACKBONE_TRAIN_YEARS = range(2015, 2023)   # 2015-2022
BACKBONE_VAL_YEARS = (2023,)
ADAPTER_TRAIN_YEARS = (2021, 2022)
ADAPTER_VAL_YEARS = (2023,)
ADAPTER_TEST_YEARS = (2024, 2025)

BACKBONES = ("iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS")
BACKBONE_PARAMS = {"hidden_dim": 128, "num_layers": 2, "dropout": 0.1}
ADAPTER_PARAMS = {"residual_scale": 1.0, "gate_bias_keep": 0.3,
                  "daily_hidden": 64, "nano_hidden": 16, "regime_hidden": 32, "dropout": 0.1}
SITE_LATITUDE = -23.762
SITE_LONGITUDE = 133.874
SITE_UTC_OFFSET_HOURS = 9.5


def default_lookback(h: int) -> int:
    return 24 if h <= 24 else 72


def contiguous_starts(ts: np.ndarray, lookback: int, horizon: int, years) -> np.ndarray:
    """Window starts whose forecast target lands in `years` and whose L+H span is
    gap-free hourly."""
    n = len(ts)
    max_start = n - lookback - horizon + 1
    if max_start <= 0:
        return np.empty(0, dtype=np.int64)
    span = np.timedelta64(lookback + horizon - 1, "h")
    tgt_year = pd.to_datetime(ts).year.to_numpy()
    yrs = set(years)
    out = []
    for s in range(max_start):
        if tgt_year[s + lookback] not in yrs:
            continue
        if ts[s + lookback + horizon - 1] - ts[s] != span:
            continue  # window crosses a missing-hour gap
        out.append(s)
    return np.asarray(out, dtype=np.int64)


class WinDS(Dataset):
    def __init__(self, values, starts, L, H, y_base=None, night_masks=None):
        self.v, self.s, self.L, self.H = values, starts, L, H
        self.yb, self.night_masks = y_base, night_masks

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = int(self.s[i])
        x = self.v[s:s + self.L]
        y = self.v[s + self.L:s + self.L + self.H, TARGET_INDEX:TARGET_INDEX + 1]
        if self.yb is None:
            return torch.from_numpy(x), torch.from_numpy(y)
        if self.night_masks is None:
            return torch.from_numpy(x), self.yb[i], torch.from_numpy(y)
        return (
            torch.from_numpy(x),
            self.yb[i],
            torch.from_numpy(y),
            torch.from_numpy(self.night_masks[i]),
        )


def load_scada(path=MAIN_SCADA_PATH):
    """Load DKASC SCADA without constructing a large mixed-type DataFrame."""
    columns = pd.read_csv(path, nrows=0).columns
    feature_columns = [
        column for column in columns if column not in ("timestamp", "is_synthetic")
    ]
    timestamps = pd.read_csv(
        path, usecols=["timestamp"], parse_dates=["timestamp"]
    )["timestamp"].to_numpy()
    values = pd.read_csv(
        path,
        usecols=feature_columns,
        dtype={column: np.float32 for column in feature_columns},
    ).to_numpy(dtype=np.float32, copy=False)
    return values, timestamps


def load_merged(horizon):
    path, full_leads, storage = MERGED[horizon if horizon <= 24 else (168 if horizon <= 168 else 336)]
    # Read the CSV in ROW CHUNKS directly into a preallocated float32 array. Loading
    # the whole h336 frame (40k x 4384) and calling df.to_numpy() transposes pandas'
    # (cols, rows) block into a full (rows, cols) copy — a ~700MB spike that OOM'd.
    # Chunked reading keeps the peak at one small chunk plus the output array.
    V = NWP_VARS_PER_STEP
    feat_cols = [c for c in pd.read_csv(path, nrows=0).columns
                 if c not in ("timestamp", "is_synthetic")]
    ts = pd.read_csv(path, usecols=["timestamp"], parse_dates=["timestamp"])["timestamp"].to_numpy()
    N = len(ts)
    out_cols = (SCADA_COLS + horizon * V) if storage == "vars_first" else len(feat_cols)
    source_stat = path.stat()
    cache_dir = CHECKPOINT_DIR / "array_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (
        f"dkasc_h{horizon}_{source_stat.st_size}_{source_stat.st_mtime_ns}.float32.mmap"
    )
    expected_bytes = N * out_cols * np.dtype(np.float32).itemsize
    if cache_path.exists() and cache_path.stat().st_size == expected_bytes:
        return np.memmap(cache_path, mode="r+", dtype=np.float32, shape=(N, out_cols)), ts

    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    values = np.memmap(temporary, mode="w+", dtype=np.float32, shape=(N, out_cols))

    dtypes = {c: np.float32 for c in feat_cols}
    row = 0
    for chunk in pd.read_csv(path, usecols=feat_cols, dtype=dtypes, chunksize=1000):
        arr = chunk.to_numpy(dtype=np.float32)   # (b, feat_cols); b small -> cheap
        b = arr.shape[0]
        values[row:row + b, :SCADA_COLS] = arr[:, :SCADA_COLS]
        if storage == "vars_first":
            nwp = arr[:, SCADA_COLS:SCADA_COLS + V * full_leads].reshape(b, V, full_leads)
            values[row:row + b, SCADA_COLS:] = nwp[:, :, :horizon].transpose(0, 2, 1).reshape(b, -1)
        else:  # leads_first (already lead-major): take first `horizon` leads
            values[row:row + b, SCADA_COLS:] = arr[:, SCADA_COLS:SCADA_COLS + horizon * V]
        row += b
    if row != N:
        raise RuntimeError(f"merged cache row mismatch: expected {N}, wrote {row}")
    values.flush()
    del values
    temporary.replace(cache_path)
    return np.memmap(cache_path, mode="r+", dtype=np.float32, shape=(N, out_cols)), ts


def train_backbone(model, tr, va, device, epochs=25):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    best, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (model(x[:, :, :SCADA_COLS]) - y).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(device), y.to(device)
                tot += (model(x[:, :, :SCADA_COLS]) - y).abs().sum().item()
                cnt += y.numel()
        val = tot / max(cnt, 1)
        sch.step(val)
        if val < best:
            best, best_state = val, clone_state_dict(model)
        if ep == 1 or ep % 5 == 0:
            print(f"  bb ep {ep:02d} val={val:,.2f}")
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def precompute(model, values, starts, L, H, device, bs=128):
    ds = WinDS(values, starts, L, H)
    dl = DataLoader(ds, batch_size=bs, shuffle=False)
    outs = []
    model.eval()
    for x, _ in dl:
        outs.append(model(x[:, :, :SCADA_COLS].to(device)).cpu())
    return torch.cat(outs)


def save_training_checkpoint(
    path, epoch, adapter, optimizer, scheduler, best, best_state, patience
):
    """Atomically persist enough state to resume after a native runtime crash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": int(epoch),
            "adapter": adapter.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best": float(best),
            "best_state": best_state,
            "patience": int(patience),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
        temporary,
    )
    temporary.replace(path)


def load_training_checkpoint(path, adapter, optimizer, scheduler, device):
    """Restore a checkpoint and return the next epoch plus early-stop state."""
    state = torch.load(path, map_location=device, weights_only=False)
    adapter.load_state_dict(state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    return (
        int(state["epoch"]) + 1,
        float(state["best"]),
        state["best_state"],
        int(state["patience"]),
    )


def train_adapter(
    adapter,
    tr,
    va,
    device,
    peak,
    epochs=50,
    early=12,
    loss_tau=0.90,
    checkpoint_path=None,
):
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best, best_state, pat = float("inf"), None, 0
    start_epoch = 1
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        start_epoch, best, best_state, pat = load_training_checkpoint(
            checkpoint_path, adapter, opt, sch, device
        )
        print(f"  resumed adapter at ep {start_epoch}")

    for ep in range(start_epoch, epochs + 1):
        adapter.train()
        for x, yb, y, night_mask in tr:
            x = x.to(device)
            yb = yb.to(device)
            y = y.to(device)
            night_mask = night_mask.to(device)
            opt.zero_grad(set_to_none=True)
            out = adapter(x, yb, night_mask)
            loss, _, _ = spara_loss(out.y_raw, y, yb, out.gate, x[:, :, :SCADA_COLS],
                                    Ppeak=float(peak), tau=float(loss_tau),
                                    keep_prior_weight=0.01,
                                    hour_sin_index=HOUR_SIN_IDX, hour_cos_index=HOUR_COS_IDX,
                                    night_mask=night_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
        sch.step()
        adapter.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for x, yb, y, night_mask in va:
                x = x.to(device)
                yb = yb.to(device)
                y = y.to(device)
                night_mask = night_mask.to(device)
                tot += (adapter(x, yb, night_mask).y_pred - y).abs().sum().item()
                cnt += y.numel()
        val = tot / max(cnt, 1)
        if val < best:
            best, best_state, pat = val, clone_state_dict(adapter), 0
        else:
            pat += 1
        if checkpoint_path is not None:
            save_training_checkpoint(
                checkpoint_path, ep, adapter, opt, sch, best, best_state, pat
            )
        if ep == 1 or ep % 10 == 0:
            print(f"  ad ep {ep:02d} val={val:,.2f}")
        if pat >= early:
            print(f"  early stop ep {ep}")
            break
    if best_state:
        adapter.load_state_dict(best_state)
    return adapter


@torch.no_grad()
def evaluate(adapter, dl, device):
    adapter.eval()
    Y, P, B, N = [], [], [], []
    for x, yb, y, night_mask in dl:
        x = x.to(device)
        yb = yb.to(device)
        y = y.to(device)
        night_mask = night_mask.to(device)
        out = adapter(x, yb, night_mask)
        Y.append(y.cpu()); P.append(out.y_pred.cpu()); B.append(yb.cpu())
        N.append(night_mask[:, :, 0].bool().cpu())
    y = torch.cat(Y)[:, :, 0]; p = torch.cat(P)[:, :, 0]; b = torch.cat(B)[:, :, 0]
    night = torch.cat(N)
    return comparison_metrics(y, p, b, night)


def run_one(
    name,
    horizon,
    lookback,
    device,
    epochs_bb,
    epochs_ad,
    loss_tau=0.90,
    run_tag=None,
    reuse_ybase=False,
):
    print(f"\n{'='*70}\nDKASC SAPRA {name} L={lookback} H={horizon}\n{'='*70}")

    # ---- backbone on full SCADA history ----
    scada_v, scada_ts = load_scada()
    bb_tr = contiguous_starts(scada_ts, lookback, horizon, BACKBONE_TRAIN_YEARS)
    bb_va = contiguous_starts(scada_ts, lookback, horizon, BACKBONE_VAL_YEARS)
    print(f"backbone windows: train={len(bb_tr):,} val={len(bb_va):,}")
    bb = build_backbone(name=name, lookback=lookback, horizon=horizon,
                        input_dim=SCADA_COLS, target_indices=(TARGET_INDEX,), **BACKBONE_PARAMS)
    bb = bb.to(device)
    bb_path = CHECKPOINT_DIR / "DKASC_backbone" / f"{name}_{lookback}_{horizon}.pt"
    if bb_path.exists():
        bb.load_state_dict(torch.load(bb_path, map_location=device, weights_only=True))
        print(f"loaded backbone: {bb_path.name}")
    else:
        tr = DataLoader(WinDS(scada_v, bb_tr, lookback, horizon), batch_size=32, shuffle=True)
        va = DataLoader(WinDS(scada_v, bb_va, lookback, horizon), batch_size=32, shuffle=False)
        bb = train_backbone(bb, tr, va, device, epochs_bb)
        bb_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bb.state_dict(), bb_path)
        print(f"saved backbone: {bb_path.name}")
    freeze_module(bb)

    # ---- adapter on NWP-covered merged data ----
    m_v, m_ts = load_merged(horizon)
    ad_tr = contiguous_starts(m_ts, lookback, horizon, ADAPTER_TRAIN_YEARS)
    ad_va = contiguous_starts(m_ts, lookback, horizon, ADAPTER_VAL_YEARS)
    ad_te = contiguous_starts(m_ts, lookback, horizon, ADAPTER_TEST_YEARS)
    print(f"adapter windows:  train={len(ad_tr):,} val={len(ad_va):,} test={len(ad_te):,}")

    development_rows = pd.to_datetime(m_ts).year.to_numpy() <= max(ADAPTER_VAL_YEARS)
    peak = float(np.nanmax(m_v[development_rows, TARGET_INDEX])) if len(ad_tr) else 1.0
    night_masks = {
        "train": night_masks_for_windows(
            DEFAULT_NIGHT_RULE,
            m_ts, ad_tr, lookback, horizon,
            SITE_LATITUDE, SITE_LONGITUDE, SITE_UTC_OFFSET_HOURS,
        ),
        "val": night_masks_for_windows(
            DEFAULT_NIGHT_RULE,
            m_ts, ad_va, lookback, horizon,
            SITE_LATITUDE, SITE_LONGITUDE, SITE_UTC_OFFSET_HOURS,
        ),
        "test": night_masks_for_windows(
            DEFAULT_NIGHT_RULE,
            m_ts, ad_te, lookback, horizon,
            SITE_LATITUDE, SITE_LONGITUDE, SITE_UTC_OFFSET_HOURS,
        ),
    }
    ybase_paths = {
        split: bb_path.parent / f"{name}_{lookback}_{horizon}_ybase_{suffix}.pt"
        for split, suffix in (("train", "tr"), ("val", "va"), ("test", "te"))
    }
    if reuse_ybase and all(path.exists() for path in ybase_paths.values()):
        print("loading cached backbone outputs")
        yb_tr = torch.load(ybase_paths["train"], map_location="cpu", weights_only=True)
        yb_va = torch.load(ybase_paths["val"], map_location="cpu", weights_only=True)
        yb_te = torch.load(ybase_paths["test"], map_location="cpu", weights_only=True)
    else:
        yb_tr = precompute(bb, m_v, ad_tr, lookback, horizon, device)
        yb_va = precompute(bb, m_v, ad_va, lookback, horizon, device)
        yb_te = precompute(bb, m_v, ad_te, lookback, horizon, device)
        for split, tensor in (("train", yb_tr), ("val", yb_va), ("test", yb_te)):
            torch.save(tensor, ybase_paths[split])

    # Backbone is only needed for precompute; free its GPU memory before adapter
    # training. Heavy backbones (iTransformer, TimeKAN) left resident at H=336
    # otherwise exhaust GPU memory and segfault during adapter backward.
    bb.to("cpu")
    del bb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bs = 32 if horizon <= 24 else (16 if horizon <= 72 else 8)
    tr = DataLoader(
        WinDS(m_v, ad_tr, lookback, horizon, yb_tr, night_masks["train"]),
        batch_size=bs, shuffle=True,
    )
    va = DataLoader(
        WinDS(m_v, ad_va, lookback, horizon, yb_va, night_masks["val"]),
        batch_size=bs, shuffle=False,
    )
    te = DataLoader(
        WinDS(m_v, ad_te, lookback, horizon, yb_te, night_masks["test"]),
        batch_size=bs, shuffle=False,
    )

    adapter = SapraAdapter(SapraConfig(
        horizon=horizon, target_dim=1, input_dim=SCADA_COLS + horizon * NWP_VARS_PER_STEP,
        nwp_start_col=SCADA_COLS, nwp_vars_per_step=NWP_VARS_PER_STEP, nwp_lead_times=horizon,
        scada_cols=SCADA_COLS, ac_power_index=TARGET_INDEX,
        regime_radiation_indices=REGIME_RAD_INDICES,
        hour_sin_index=HOUR_SIN_IDX, hour_cos_index=HOUR_COS_IDX,
        month_sin_index=MONTH_SIN_IDX, month_cos_index=MONTH_COS_IDX,
        peak_capacity=peak, **ADAPTER_PARAMS)).to(device)
    print(f"SAPRA params: {sum(p.numel() for p in adapter.parameters()):,}  peak={peak:,.1f} kW")

    out = CHECKPOINT_DIR / "SAPRA_DKASC"
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{run_tag}" if run_tag else ""
    tag = f"SAPRA_DKASC_{name}_{lookback}_{horizon}{suffix}"
    training_state_path = out / f"{tag}_training_state.pt"
    t0 = time.time()
    adapter = train_adapter(
        adapter,
        tr,
        va,
        device,
        peak,
        epochs_ad,
        loss_tau=loss_tau,
        checkpoint_path=training_state_path,
    )
    m = evaluate(adapter, te, device)
    dt = time.time() - t0
    gain = (m["mae_base"] - m["mae"]) / max(m["mae_base"], 1e-9) * 100
    physics_gain = (
        (m["mae_base"] - m["mae_base_phys"])
        / max(m["mae_base"], 1e-9) * 100
    )
    gain_vs_physics = (
        (m["mae_base_phys"] - m["mae"])
        / max(m["mae_base_phys"], 1e-9) * 100
    )
    pgain = (m["peak_mae_base"] - m["peak_mae"]) / max(m["peak_mae_base"], 1e-9) * 100
    pgain_vs_physics = (
        (m["peak_mae_base_phys"] - m["peak_mae"])
        / max(m["peak_mae_base_phys"], 1e-9) * 100
    )
    print(
        f"Base={m['mae_base']:.3f} Base+Phys={m['mae_base_phys']:.3f} "
        f"SAPRA={m['mae']:.3f} kW  Gain/Phys={gain_vs_physics:+.1f}%  "
        f"Peak/Phys={pgain_vs_physics:+.1f}%  R2={m['r2']:.4f}"
    )

    torch.save(adapter.state_dict(), out / f"{tag}_adapter.pt")
    with open(out / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"backbone": name, "L": lookback, "H": horizon, "peak": peak,
                   "loss_tau": float(loss_tau), "gain": gain,
                   "physics_gain": physics_gain, "gain_vs_physics": gain_vs_physics,
                   "peak_gain": pgain, "peak_gain_vs_physics": pgain_vs_physics,
                   "train_time": dt, "metrics": m}, f, indent=2)
    return {"backbone": name, "gain": gain, "gain_vs_physics": gain_vs_physics,
            "mae": m["mae"], "base": m["mae_base"],
            "base_phys": m["mae_base_phys"], "r2": m["r2"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=BACKBONES, default="LSTM")
    ap.add_argument("--all-backbones", action="store_true")
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--lookback", type=int, default=None)
    ap.add_argument("--backbone-epochs", type=int, default=25)
    ap.add_argument("--adapter-epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss-tau", type=float, default=0.90)
    ap.add_argument("--run-tag", type=str, default=None)
    ap.add_argument("--reuse-ybase", action="store_true")
    args = ap.parse_args()
    if not 0.0 < args.loss_tau < 1.0:
        ap.error("--loss-tau must lie strictly between 0 and 1")

    device = resolve_device()
    seed_everything(args.seed, deterministic=True)
    L = args.lookback or default_lookback(args.horizon)
    names = BACKBONES if args.all_backbones else (args.backbone,)
    print(f"device={device}  horizon={args.horizon}  lookback={L}  backbones={names}")

    rows = [run_one(n, args.horizon, L, device, args.backbone_epochs, args.adapter_epochs,
                    args.loss_tau, args.run_tag, args.reuse_ybase)
            for n in names]
    print(f"\n{'Backbone':<14}{'Base':>10}{'Base+P':>10}{'SAPRA':>10}{'Gain/P':>9}{'R2':>8}")
    for r in rows:
        print(f"{r['backbone']:<14}{r['base']:>10.3f}{r['base_phys']:>10.3f}"
              f"{r['mae']:>10.3f}{r['gain_vs_physics']:>+8.1f}%{r['r2']:>8.3f}")


if __name__ == "__main__":
    main()
