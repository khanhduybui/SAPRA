"""Unified SAPRA training entrypoint.

Examples:
    python code/train.py --backbone LSTM --horizon 24
    python code/train.py --all-backbones --lookback 72 --horizon 168
    python code/train.py --config code/configs/sapra_h336.json --all-backbones
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapter.spara import SapraAdapter, SapraConfig
from backbones import build_backbone
from data import WindowDataset
from schema import (
    TRUNGNAM_CKPT_DIR as CHECKPOINT_DIR,
    HOUR_COS_INDEX,
    HOUR_SIN_INDEX,
    MERGED_H168_PATH,
    MERGED_H24_PATH,
    MERGED_H336_PATH,
    NWP_LEADS_H168,
    NWP_LEADS_H24,
    NWP_LEADS_H336,
    NWP_START,
    NWP_VARS_PER_STEP,
    SCADA_COLS,
    drop_auxiliary_columns,
    radiation_indices as resolve_radiation_indices,
    target_indices as resolve_target_indices,
    vars_first_nwp_to_lead_major,
    year_split_starts,
)
from spara_loss import spara_loss
from utils import (
    clone_state_dict,
    comparison_metrics,
    freeze_module,
    load_json_config,
    resolve_device,
    seed_everything,
    DEFAULT_NIGHT_RULE,
    night_masks_for_windows,
)


BACKBONES = ("iTransformer", "LSTM", "DLinear", "TSMixer", "TimeKAN", "NHiTS")
DEFAULT_BACKBONE = "LSTM"
DEFAULT_BACKBONE_PARAMS = {
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.1,
}
DEFAULT_ADAPTER_PARAMS = {
    "residual_scale": 1.0,
    "gate_bias_keep": 0.3,
    "daily_hidden": 64,
    "nano_hidden": 16,
    "regime_hidden": 32,
    "dropout": 0.1,
}
SITE_LATITUDE = 11.64
SITE_LONGITUDE = 108.94
SITE_UTC_OFFSET_HOURS = 7.0


class CachedDataset(Dataset):
    """Adapter dataset with frozen backbone outputs precomputed."""

    def __init__(
        self, values, starts, lookback, horizon, target_indices, y_base, night_masks
    ):
        self.values = values
        self.starts = starts
        self.lookback = lookback
        self.horizon = horizon
        self.target_indices = target_indices
        self.y_base = y_base
        self.night_masks = night_masks

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = int(self.starts[idx])
        x = self.values[start : start + self.lookback]
        y = self.values[
            start + self.lookback : start + self.lookback + self.horizon,
            self.target_indices,
        ]
        return (
            torch.from_numpy(x),
            self.y_base[idx],
            torch.from_numpy(y),
            torch.from_numpy(self.night_masks[idx]),
        )


def default_lookback(horizon: int) -> int:
    if horizon <= 24:
        return 24
    return 72


def default_batch_size(horizon: int) -> int:
    if horizon <= 24:
        return 32
    if horizon <= 72:
        return 16
    if horizon <= 168:
        return 8
    return 4


def dataset_spec(horizon: int):
    if horizon <= NWP_LEADS_H24:
        return MERGED_H24_PATH, NWP_LEADS_H24, "leads_first"
    if horizon <= NWP_LEADS_H168:
        return MERGED_H168_PATH, NWP_LEADS_H168, "vars_first"
    if horizon <= NWP_LEADS_H336:
        return MERGED_H336_PATH, NWP_LEADS_H336, "vars_first"
    raise ValueError(f"horizon={horizon} exceeds available {NWP_LEADS_H336} NWP leads")


def load_dataset(lookback: int, horizon: int) -> dict:
    csv_path, full_leads, storage = dataset_spec(horizon)
    raw_df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    timestamps = raw_df["timestamp"].to_numpy()
    df = drop_auxiliary_columns(raw_df)
    df = df.replace([np.inf, -np.inf], np.nan)
    valid = ~df.isna().any(axis=1)
    timestamps = timestamps[valid.to_numpy()]
    df = df.loc[valid].reset_index(drop=True)

    columns = list(df.columns)
    raw_values = df.to_numpy(dtype=np.float32)
    if storage == "vars_first":
        values = vars_first_nwp_to_lead_major(raw_values, horizon, full_leads)
    else:
        values = raw_values

    target_idx = resolve_target_indices(columns, context=csv_path.name)
    train_starts, val_starts, test_starts = year_split_starts(
        len(df), lookback, horizon
    )
    peak = float(
        np.nanmax(values[: train_starts[-1] + lookback + horizon, target_idx])
    )
    starts_by_split = {
        "train": train_starts,
        "val": val_starts,
        "test": test_starts,
    }
    night_masks = {
        split: night_masks_for_windows(
            DEFAULT_NIGHT_RULE,
            timestamps,
            starts,
            lookback,
            horizon,
            SITE_LATITUDE,
            SITE_LONGITUDE,
            SITE_UTC_OFFSET_HOURS,
        )
        for split, starts in starts_by_split.items()
    }

    return {
        "csv_path": csv_path,
        "values": values,
        "timestamps": timestamps,
        "columns": columns,
        "target_idx": target_idx,
        "radiation_idx": resolve_radiation_indices(columns),
        "train_starts": train_starts,
        "val_starts": val_starts,
        "test_starts": test_starts,
        "peak": peak,
        "night_masks": night_masks,
    }


def make_window_loader(data, split: str, lookback: int, horizon: int, batch_size: int, shuffle: bool):
    starts = data[f"{split}_starts"]
    ds = WindowDataset(data["values"], starts, lookback, horizon, data["target_idx"])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def make_cached_loader(data, split: str, lookback: int, horizon: int, batch_size: int, y_base, shuffle: bool):
    starts = data[f"{split}_starts"]
    ds = CachedDataset(
        data["values"],
        starts,
        lookback,
        horizon,
        data["target_idx"],
        y_base,
        data["night_masks"][split],
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def infer_backbone_kwargs(state_dict: dict) -> dict:
    kwargs = {}
    for key, value in state_dict.items():
        if key.startswith("encoder.") and key.endswith(".weight"):
            kwargs["hidden_dim"] = value.shape[0]
            break
    return kwargs


def backbone_path(name: str, lookback: int, horizon: int) -> Path:
    return CHECKPOINT_DIR / f"{name}_Hybrid" / f"{name}_Hybrid_{lookback}_{horizon}_backbone_best.pt"


def build_or_load_backbone(
    name: str,
    lookback: int,
    horizon: int,
    target_idx,
    device,
    force_train: bool,
    backbone_params: dict[str, Any],
):
    path = backbone_path(name, lookback, horizon)
    if path.exists() and not force_train:
        print(f"Loading backbone: {path}")
        state = torch.load(path, map_location=device, weights_only=True)
        kwargs = dict(backbone_params)
        kwargs.update(infer_backbone_kwargs(state))
        model = build_backbone(
            name=name,
            lookback=lookback,
            horizon=horizon,
            input_dim=SCADA_COLS,
            target_indices=target_idx,
            **kwargs,
        )
        model.load_state_dict(state)
        return model.to(device), True

    model = build_backbone(
        name=name,
        lookback=lookback,
        horizon=horizon,
        input_dim=SCADA_COLS,
        target_indices=target_idx,
        **backbone_params,
    )
    return model.to(device), False


def train_backbone(model, train_loader, val_loader, device, epochs: int, lr: float = 1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    best_loss, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(x[:, :, :SCADA_COLS])
            loss = (pred - y).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x[:, :, :SCADA_COLS])
                total += (pred - y).abs().sum().item()
                count += y.numel()
        val = total / max(count, 1)
        sch.step(val)
        if val < best_loss:
            best_loss, best_state = val, clone_state_dict(model)
        if epoch == 1 or epoch % 5 == 0:
            print(f"  backbone ep {epoch:02d} val={val:,.0f} lr={opt.param_groups[0]['lr']:.1e}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def precompute_backbone(model, data, split: str, lookback: int, horizon: int, batch_size: int, device):
    loader = make_window_loader(data, split, lookback, horizon, batch_size, shuffle=False)
    outputs = []
    model.eval()
    for x, _, _ in loader:
        outputs.append(model(x[:, :, :SCADA_COLS].to(device)).cpu())
    return torch.cat(outputs)


def train_adapter(
    adapter,
    train_loader,
    val_loader,
    device,
    peak,
    epochs: int,
    early_stop: int,
    loss_tau: float,
):
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_mae, best_state, patience = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        adapter.train()
        for x, y_base, y, night_mask in train_loader:
            x = x.to(device)
            y_base = y_base.to(device)
            y = y.to(device)
            night_mask = night_mask.to(device)
            opt.zero_grad(set_to_none=True)
            out = adapter(x, y_base, night_mask)
            loss, _, _ = spara_loss(
                out.y_raw,
                y,
                y_base,
                out.gate,
                x[:, :, :SCADA_COLS],
                Ppeak=float(peak),
                tau=float(loss_tau),
                keep_prior_weight=0.01,
                night_mask=night_mask,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
        sch.step()

        adapter.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y_base, y, night_mask in val_loader:
                x = x.to(device)
                y_base = y_base.to(device)
                y = y.to(device)
                night_mask = night_mask.to(device)
                pred = adapter(x, y_base, night_mask).y_pred
                total += (pred - y).abs().sum().item()
                count += y.numel()
        val = total / max(count, 1)
        if val < best_mae:
            best_mae, best_state, patience = val, clone_state_dict(adapter), 0
        else:
            patience += 1
            if patience >= early_stop:
                print(f"  early stop at adapter ep {epoch}")
                break
        if epoch == 1 or epoch % 10 == 0:
            print(f"  adapter ep {epoch:02d} val={val:,.0f}")

    if best_state is not None:
        adapter.load_state_dict(best_state)
    return adapter


@torch.no_grad()
def evaluate(adapter, loader, device):
    adapter.eval()
    all_y, all_pred, all_base, all_night, all_gate = [], [], [], [], []
    for x, y_base, y, night_mask in loader:
        x = x.to(device)
        y_base = y_base.to(device)
        y = y.to(device)
        night_mask = night_mask.to(device)
        out = adapter(x, y_base, night_mask)
        all_y.append(y.cpu())
        all_base.append(y_base.cpu())
        all_pred.append(out.y_pred.cpu())
        all_gate.append(out.gate.cpu())
        all_night.append(night_mask[:, :, 0].bool().cpu())

    y = torch.cat(all_y)
    base = torch.cat(all_base)
    pred = torch.cat(all_pred)
    night = torch.cat(all_night)
    ac_y, ac_b, ac_p = y[:, :, 0], base[:, :, 0], pred[:, :, 0]
    metrics = comparison_metrics(ac_y, ac_p, ac_b, night)
    metrics["gate_mean"] = float(torch.cat(all_gate).mean())
    return metrics


def save_ybase(name, lookback, horizon, yb_tr, yb_va, yb_te):
    out = CHECKPOINT_DIR / f"{name}_Hybrid"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(yb_tr, out / f"{name}_Hybrid_{lookback}_{horizon}_ybase_tr.pt")
    torch.save(yb_va, out / f"{name}_Hybrid_{lookback}_{horizon}_ybase_va.pt")
    torch.save(yb_te, out / f"{name}_Hybrid_{lookback}_{horizon}_ybase_te.pt")


def run_one(name: str, args, data, device):
    lookback, horizon = args.lookback, args.horizon
    print(f"\n{'=' * 72}\nSAPRA {name} L={lookback} H={horizon}\n{'=' * 72}")
    print(
        f"data={data['csv_path'].name} train={len(data['train_starts']):,} "
        f"val={len(data['val_starts']):,} test={len(data['test_starts']):,} "
        f"peak={data['peak']:,.0f}W"
    )

    backbone, loaded = build_or_load_backbone(
        name,
        lookback,
        horizon,
        data["target_idx"],
        device,
        args.force_train_backbone,
        args.backbone_params,
    )
    if not loaded:
        print("Training backbone from scratch...")
        tr = make_window_loader(data, "train", lookback, horizon, args.batch_size, True)
        va = make_window_loader(data, "val", lookback, horizon, args.batch_size, False)
        backbone = train_backbone(backbone, tr, va, device, args.backbone_epochs)
        path = backbone_path(name, lookback, horizon)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(backbone.state_dict(), path)
        print(f"Saved backbone: {path}")

    backbone.eval()
    freeze_module(backbone)
    ybase_dir = CHECKPOINT_DIR / f"{name}_Hybrid"
    ybase_paths = {
        split: ybase_dir / f"{name}_Hybrid_{lookback}_{horizon}_ybase_{suffix}.pt"
        for split, suffix in (("train", "tr"), ("val", "va"), ("test", "te"))
    }
    if args.reuse_ybase and all(path.exists() for path in ybase_paths.values()):
        print("Loading cached backbone outputs...")
        yb_tr = torch.load(ybase_paths["train"], map_location="cpu", weights_only=True)
        yb_va = torch.load(ybase_paths["val"], map_location="cpu", weights_only=True)
        yb_te = torch.load(ybase_paths["test"], map_location="cpu", weights_only=True)
    else:
        print("Precomputing backbone outputs...")
        yb_tr = precompute_backbone(backbone, data, "train", lookback, horizon, args.precompute_batch_size, device)
        yb_va = precompute_backbone(backbone, data, "val", lookback, horizon, args.precompute_batch_size, device)
        yb_te = precompute_backbone(backbone, data, "test", lookback, horizon, args.precompute_batch_size, device)
    if args.save_ybase:
        save_ybase(name, lookback, horizon, yb_tr, yb_va, yb_te)

    tr = make_cached_loader(data, "train", lookback, horizon, args.batch_size, yb_tr, True)
    va = make_cached_loader(data, "val", lookback, horizon, args.batch_size, yb_va, False)
    te = make_cached_loader(data, "test", lookback, horizon, args.batch_size, yb_te, False)

    adapter_params = args.adapter_params
    adapter = SapraAdapter(
        SapraConfig(
            horizon=horizon,
            target_dim=2,
            input_dim=NWP_START + horizon * NWP_VARS_PER_STEP,
            nwp_start_col=NWP_START,
            nwp_vars_per_step=NWP_VARS_PER_STEP,
            nwp_lead_times=horizon,
            hour_sin_index=HOUR_SIN_INDEX,
            hour_cos_index=HOUR_COS_INDEX,
            residual_scale=float(adapter_params["residual_scale"]),
            gate_bias_keep=float(adapter_params["gate_bias_keep"]),
            daily_hidden=int(adapter_params["daily_hidden"]),
            nano_hidden=int(adapter_params["nano_hidden"]),
            regime_hidden=int(adapter_params["regime_hidden"]),
            dropout=float(adapter_params["dropout"]),
            peak_capacity=float(data["peak"]),
        )
    ).to(device)
    print(f"SAPRA params: {sum(p.numel() for p in adapter.parameters()):,}")

    t0 = time.time()
    adapter = train_adapter(
        adapter,
        tr,
        va,
        device,
        data["peak"],
        args.adapter_epochs,
        args.early_stop,
        args.loss_tau,
    )
    metrics = evaluate(adapter, te, device)
    elapsed = time.time() - t0

    gain = (metrics["mae_base"] - metrics["mae"]) / max(metrics["mae_base"], 1e-9) * 100
    physics_gain = (
        (metrics["mae_base"] - metrics["mae_base_phys"])
        / max(metrics["mae_base"], 1e-9)
        * 100
    )
    gain_vs_physics = (
        (metrics["mae_base_phys"] - metrics["mae"])
        / max(metrics["mae_base_phys"], 1e-9)
        * 100
    )
    peak_gain = (
        (metrics["peak_mae_base"] - metrics["peak_mae"])
        / max(metrics["peak_mae_base"], 1e-9)
        * 100
    )
    peak_gain_vs_physics = (
        (metrics["peak_mae_base_phys"] - metrics["peak_mae"])
        / max(metrics["peak_mae_base_phys"], 1e-9)
        * 100
    )
    print(
        f"Base={metrics['mae_base']:,.0f} Base+Phys={metrics['mae_base_phys']:,.0f} "
        f"SAPRA={metrics['mae']:,.0f} Gain/Phys={gain_vs_physics:+.1f}% "
        f"Peak/Phys={peak_gain_vs_physics:+.1f}% R2={metrics['r2']:.4f}"
    )

    out = CHECKPOINT_DIR / "SAPRA"
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    tag = f"SAPRA_{name}_{lookback}_{horizon}{suffix}"
    torch.save(adapter.state_dict(), out / f"{tag}_adapter_best.pt")
    with open(out / f"{tag}_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "backbone": name,
                "L": lookback,
                "H": horizon,
                "peak": float(data["peak"]),
                "gain": float(gain),
                "physics_gain": float(physics_gain),
                "gain_vs_physics": float(gain_vs_physics),
                "peak_gain": float(peak_gain),
                "peak_gain_vs_physics": float(peak_gain_vs_physics),
                "params": sum(p.numel() for p in adapter.parameters()),
                "train_time": float(elapsed),
                "metrics": {k: float(v) for k, v in metrics.items()},
                "config_path": str(args.config) if args.config else None,
                "training": {
                    "lookback": int(lookback),
                    "horizon": int(horizon),
                    "batch_size": int(args.batch_size),
                    "backbone_epochs": int(args.backbone_epochs),
                    "adapter_epochs": int(args.adapter_epochs),
                    "early_stop": int(args.early_stop),
                    "loss_tau": float(args.loss_tau),
                },
                "backbone_params": args.backbone_params,
                "adapter_params": args.adapter_params,
            },
            f,
            indent=2,
        )
    return {
        "backbone": name,
        "gain": gain,
        "gain_vs_physics": gain_vs_physics,
        "mae": metrics["mae"],
        "base": metrics["mae_base"],
        "base_phys": metrics["mae_base_phys"],
    }


def config_get(mapping: dict, *keys: str, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def validate_backbone_names(names) -> tuple[str, ...]:
    selected = tuple(names or ())
    unknown = [name for name in selected if name not in BACKBONES]
    if unknown:
        raise ValueError(f"Unknown backbones in config: {unknown}. Available: {BACKBONES}")
    return selected


def apply_config(args: argparse.Namespace) -> argparse.Namespace:
    cfg = load_json_config(Path(args.config)) if args.config else {}
    training = cfg.get("training", {})

    args.config_backbones = validate_backbone_names(cfg.get("backbones"))
    if args.backbone is None:
        args.backbone = cfg.get("backbone")
    if args.backbone is not None and args.backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone: {args.backbone}. Available: {BACKBONES}")

    args.all_backbones = bool(args.all_backbones or cfg.get("all_backbones", False))
    args.deterministic = bool(args.deterministic or cfg.get("deterministic", False))

    if args.horizon is None:
        args.horizon = int(config_get(training, "horizon", default=24))
    if args.lookback is None:
        args.lookback = config_get(training, "lookback")
    if args.lookback is None:
        args.lookback = default_lookback(args.horizon)
    args.lookback = int(args.lookback)

    if args.batch_size is None:
        args.batch_size = int(
            config_get(training, "batch_size", default=default_batch_size(args.horizon))
        )
    if args.backbone_epochs is None:
        args.backbone_epochs = int(config_get(training, "backbone_epochs", "epochs", default=25))
    if args.adapter_epochs is None:
        args.adapter_epochs = int(config_get(training, "adapter_epochs", default=50))
    if args.early_stop is None:
        args.early_stop = int(config_get(training, "early_stop", "early_stop_patience", default=12))
    if args.precompute_batch_size is None:
        args.precompute_batch_size = int(config_get(training, "precompute_batch_size", default=128))
    if args.seed is None:
        args.seed = int(config_get(cfg, "seed", default=42))
    if args.loss_tau is None:
        args.loss_tau = float(config_get(training, "loss_tau", default=0.90))
    if not 0.0 < args.loss_tau < 1.0:
        raise ValueError("loss_tau must lie strictly between 0 and 1")

    args.backbone_params = dict(DEFAULT_BACKBONE_PARAMS)
    args.backbone_params.update(cfg.get("backbone_params", {}))
    args.adapter_params = dict(DEFAULT_ADAPTER_PARAMS)
    args.adapter_params.update(cfg.get("adapter_params", {}))
    return args


def selected_backbones(args: argparse.Namespace) -> tuple[str, ...]:
    if args.all_backbones:
        return args.config_backbones or BACKBONES
    if args.backbone is not None:
        return (args.backbone,)
    if args.config_backbones:
        return args.config_backbones
    return (DEFAULT_BACKBONE,)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SAPRA with a unified CLI.")
    parser.add_argument("--config", type=Path, default=None, help="Experiment JSON from code/configs/.")
    parser.add_argument("--backbone", choices=BACKBONES, default=None)
    parser.add_argument("--all-backbones", action="store_true")
    parser.add_argument("--lookback", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--backbone-epochs", type=int, default=None)
    parser.add_argument("--adapter-epochs", type=int, default=None)
    parser.add_argument("--early-stop", type=int, default=None)
    parser.add_argument("--precompute-batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--loss-tau", type=float, default=None)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--force-train-backbone", action="store_true")
    parser.add_argument("--save-ybase", action="store_true")
    parser.add_argument("--reuse-ybase", action="store_true")
    return apply_config(parser.parse_args())


def main():
    args = parse_args()
    device = resolve_device()
    seed_everything(args.seed, deterministic=args.deterministic)

    data = load_dataset(args.lookback, args.horizon)
    names = selected_backbones(args)
    results = [run_one(name, args, data, device) for name in names]

    print(f"\n{'Backbone':<15} {'Base':>10} {'Base+P':>10} {'SAPRA':>10} {'Gain/P':>8}")
    for row in results:
        print(
            f"{row['backbone']:<15} {row['base']:>10,.0f} {row['base_phys']:>10,.0f} "
            f"{row['mae']:>10,.0f} {row['gain_vs_physics']:>+7.1f}%"
        )


if __name__ == "__main__":
    main()
