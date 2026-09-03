"""Evaluate raw backbone, Backbone+Physics, and SAPRA on identical windows."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from _common import ROOT  # noqa: F401  (also puts code/ on sys.path)

from adapter.spara import SapraAdapter, SapraConfig
from backbones import build_backbone
from dkasc import train_dkasc as dkasc
from schema import (
    DKASC_CKPT_DIR,
    HOUR_COS_INDEX,
    HOUR_SIN_INDEX,
    NWP_START,
    NWP_VARS_PER_STEP,
    TRUNGNAM_CKPT_DIR,
)
from trungnam.train import (
    BACKBONES,
    DEFAULT_ADAPTER_PARAMS,
    default_batch_size,
    default_lookback,
    evaluate,
    load_dataset,
    make_cached_loader,
)
from utils import DEFAULT_NIGHT_RULE, night_masks_for_windows, resolve_device


HORIZONS = (24, 48, 72, 168, 336)


def percentage_gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1e-9) * 100.0


def build_trungnam_adapter(horizon: int, peak: float, device: torch.device) -> SapraAdapter:
    params = DEFAULT_ADAPTER_PARAMS
    return SapraAdapter(
        SapraConfig(
            horizon=horizon,
            target_dim=2,
            input_dim=NWP_START + horizon * NWP_VARS_PER_STEP,
            nwp_start_col=NWP_START,
            nwp_vars_per_step=NWP_VARS_PER_STEP,
            nwp_lead_times=horizon,
            hour_sin_index=HOUR_SIN_INDEX,
            hour_cos_index=HOUR_COS_INDEX,
            residual_scale=float(params["residual_scale"]),
            gate_bias_keep=float(params["gate_bias_keep"]),
            daily_hidden=int(params["daily_hidden"]),
            nano_hidden=int(params["nano_hidden"]),
            regime_hidden=int(params["regime_hidden"]),
            dropout=float(params["dropout"]),
            peak_capacity=float(peak),
        )
    ).to(device)


def evaluate_trungnam(horizon: int, backbones, device: torch.device) -> dict:
    lookback = default_lookback(horizon)
    data = load_dataset(lookback, horizon)
    rows = []
    for name in backbones:
        base_dir = TRUNGNAM_CKPT_DIR / f"{name}_Hybrid"
        ybase_path = base_dir / f"{name}_Hybrid_{lookback}_{horizon}_ybase_te.pt"
        adapter_path = (
            TRUNGNAM_CKPT_DIR
            / "SAPRA"
            / f"SAPRA_{name}_{lookback}_{horizon}_adapter_best.pt"
        )
        if not ybase_path.exists() or not adapter_path.exists():
            raise FileNotFoundError(f"missing checkpoint/cache for {name}, H={horizon}")

        y_base = torch.load(ybase_path, map_location="cpu", weights_only=True)
        loader = make_cached_loader(
            data,
            "test",
            lookback,
            horizon,
            default_batch_size(horizon),
            y_base,
            False,
        )
        adapter = build_trungnam_adapter(horizon, data["peak"], device)
        adapter.load_state_dict(
            torch.load(adapter_path, map_location=device, weights_only=True)
        )
        metrics = evaluate(adapter, loader, device)
        row = {
            "backbone": name,
            "metrics": metrics,
            "physics_gain": percentage_gain(
                metrics["mae_base"], metrics["mae_base_phys"]
            ),
            "gain_vs_physics": percentage_gain(
                metrics["mae_base_phys"], metrics["mae"]
            ),
            "peak_gain_vs_physics": percentage_gain(
                metrics["peak_mae_base_phys"], metrics["peak_mae"]
            ),
        }
        rows.append(row)
        print(
            f"TN H={horizon:>3} {name:<14} "
            f"Base={metrics['mae_base']/1000:.2f} "
            f"Base+P={metrics['mae_base_phys']/1000:.2f} "
            f"SAPRA={metrics['mae']/1000:.2f} kW "
            f"Gain/P={row['gain_vs_physics']:+.1f}%"
        )

    result = {
        "site": "Trung Nam",
        "horizon": horizon,
        "lookback": lookback,
        "night_rule": DEFAULT_NIGHT_RULE,
        "rows": rows,
    }
    output = TRUNGNAM_CKPT_DIR / "SAPRA" / f"physics_control_h{horizon}.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def build_dkasc_adapter(horizon: int, peak: float, device: torch.device) -> SapraAdapter:
    return SapraAdapter(
        SapraConfig(
            horizon=horizon,
            target_dim=1,
            input_dim=dkasc.SCADA_COLS + horizon * NWP_VARS_PER_STEP,
            nwp_start_col=dkasc.SCADA_COLS,
            nwp_vars_per_step=NWP_VARS_PER_STEP,
            nwp_lead_times=horizon,
            scada_cols=dkasc.SCADA_COLS,
            ac_power_index=dkasc.TARGET_INDEX,
            regime_radiation_indices=dkasc.REGIME_RAD_INDICES,
            hour_sin_index=dkasc.HOUR_SIN_IDX,
            hour_cos_index=dkasc.HOUR_COS_IDX,
            month_sin_index=dkasc.MONTH_SIN_IDX,
            month_cos_index=dkasc.MONTH_COS_IDX,
            peak_capacity=peak,
            **dkasc.ADAPTER_PARAMS,
        )
    ).to(device)


def evaluate_dkasc(horizon: int, backbones, device: torch.device) -> dict:
    lookback = dkasc.default_lookback(horizon)
    values, timestamps = dkasc.load_merged(horizon)
    starts = dkasc.contiguous_starts(
        timestamps, lookback, horizon, dkasc.ADAPTER_TEST_YEARS
    )
    night_masks = night_masks_for_windows(
        DEFAULT_NIGHT_RULE,
        timestamps,
        starts,
        lookback,
        horizon,
        dkasc.SITE_LATITUDE,
        dkasc.SITE_LONGITUDE,
        dkasc.SITE_UTC_OFFSET_HOURS,
    )
    development_rows = (
        pd.to_datetime(timestamps).year.to_numpy() <= max(dkasc.ADAPTER_VAL_YEARS)
    )
    peak = float(np.nanmax(values[development_rows, dkasc.TARGET_INDEX]))
    batch_size = 32 if horizon <= 24 else (16 if horizon <= 72 else 8)

    rows = []
    backbone_dir = DKASC_CKPT_DIR / "DKASC_backbone"
    adapter_dir = DKASC_CKPT_DIR / "SAPRA_DKASC"
    for name in backbones:
        backbone_path = backbone_dir / f"{name}_{lookback}_{horizon}.pt"
        ybase_path = backbone_dir / f"{name}_{lookback}_{horizon}_ybase_te.pt"
        adapter_path = (
            adapter_dir / f"SAPRA_DKASC_{name}_{lookback}_{horizon}_adapter.pt"
        )
        if not backbone_path.exists() or not adapter_path.exists():
            raise FileNotFoundError(f"missing checkpoint for {name}, H={horizon}")

        if ybase_path.exists():
            y_base = torch.load(ybase_path, map_location="cpu", weights_only=True)
        else:
            backbone = build_backbone(
                name=name,
                lookback=lookback,
                horizon=horizon,
                input_dim=dkasc.SCADA_COLS,
                target_indices=(dkasc.TARGET_INDEX,),
                **dkasc.BACKBONE_PARAMS,
            ).to(device)
            backbone.load_state_dict(
                torch.load(backbone_path, map_location=device, weights_only=True)
            )
            y_base = dkasc.precompute(
                backbone, values, starts, lookback, horizon, device
            )
            torch.save(y_base, ybase_path)
            backbone.to("cpu")
            del backbone
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        loader = DataLoader(
            dkasc.WinDS(values, starts, lookback, horizon, y_base, night_masks),
            batch_size=batch_size,
            shuffle=False,
        )
        adapter = build_dkasc_adapter(horizon, peak, device)
        adapter.load_state_dict(
            torch.load(adapter_path, map_location=device, weights_only=True)
        )
        metrics = dkasc.evaluate(adapter, loader, device)
        row = {
            "backbone": name,
            "metrics": metrics,
            "physics_gain": percentage_gain(
                metrics["mae_base"], metrics["mae_base_phys"]
            ),
            "gain_vs_physics": percentage_gain(
                metrics["mae_base_phys"], metrics["mae"]
            ),
            "peak_gain_vs_physics": percentage_gain(
                metrics["peak_mae_base_phys"], metrics["peak_mae"]
            ),
        }
        rows.append(row)
        print(
            f"DK H={horizon:>3} {name:<14} "
            f"Base={metrics['mae_base']:.2f} "
            f"Base+P={metrics['mae_base_phys']:.2f} "
            f"SAPRA={metrics['mae']:.2f} kW "
            f"Gain/P={row['gain_vs_physics']:+.1f}%"
        )
        adapter.to("cpu")
        del adapter, loader, y_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result = {
        "site": "DKASC",
        "horizon": horizon,
        "lookback": lookback,
        "night_rule": DEFAULT_NIGHT_RULE,
        "rows": rows,
    }
    output = adapter_dir / f"physics_control_h{horizon}.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--site", choices=("trungnam", "dkasc", "both"), default="trungnam"
    )
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=24)
    parser.add_argument("--all-horizons", action="store_true")
    parser.add_argument("--backbone", choices=BACKBONES, default="LSTM")
    parser.add_argument("--all-backbones", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device()
    horizons = HORIZONS if args.all_horizons else (args.horizon,)
    backbones = BACKBONES if args.all_backbones else (args.backbone,)
    for horizon in horizons:
        if args.site in ("trungnam", "both"):
            evaluate_trungnam(horizon, backbones, device)
        if args.site in ("dkasc", "both"):
            evaluate_dkasc(horizon, backbones, device)


if __name__ == "__main__":
    main()
