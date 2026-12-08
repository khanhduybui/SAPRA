"""Shared utilities for solar forecasting experiments."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from schema import HOUR_COS_INDEX, HOUR_SIN_INDEX


def load_json_config(
    config_path: Path,
    *,
    horizon: int | None = None,
    lookback: int | None = None,
) -> dict[str, Any]:
    """Load a JSON config and apply optional horizon/lookback overrides."""

    with open(config_path, encoding="utf-8") as f:
        cfg: dict[str, Any] = json.load(f)
    if horizon is not None:
        cfg["training"]["horizon"] = horizon
    if lookback is not None:
        cfg["training"]["lookback"] = lookback
    return cfg


def resolve_device(force_cpu: bool = False) -> torch.device:
    """Return the training device selected by CLI flags and CUDA availability."""

    return torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")


def clone_state_dict(module: nn.Module) -> dict[str, Tensor]:
    """Clone a module state dict onto CPU for best-checkpoint tracking."""

    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def freeze_module(module: nn.Module) -> None:
    """Freeze all parameters and switch the module to eval mode."""

    for parameter in module.parameters():
        parameter.requires_grad = False
    module.eval()


def hour_from_cyclic(hour_sin: Tensor, hour_cos: Tensor) -> Tensor:
    """Recover hour-of-day in [0, 24) from sin/cos features."""

    hour = torch.atan2(hour_sin, hour_cos) * 24.0 / (2.0 * torch.pi)
    return torch.remainder(hour, 24.0)


def future_hours_from_last_step(
    x: Tensor,
    horizon: int,
    hour_sin_col: int = HOUR_SIN_INDEX,
    hour_cos_col: int = HOUR_COS_INDEX,
) -> Tensor:
    """Future hour-of-day grid [B, H], built from the last lookback step."""

    current_hour = hour_from_cyclic(x[:, -1, hour_sin_col], x[:, -1, hour_cos_col])
    offsets = torch.arange(1, horizon + 1, device=x.device, dtype=x.dtype)
    return torch.remainder(current_hour.unsqueeze(1) + offsets.unsqueeze(0), 24.0)


def smooth_daylight_mask(
    x: Tensor,
    horizon: int,
    hour_sin_col: int = HOUR_SIN_INDEX,
    hour_cos_col: int = HOUR_COS_INDEX,
    sunrise: float = 5.5,
    sunset: float = 18.5,
    sharpness: float = 3.0,
) -> Tensor:
    """Smooth daylight mask [B, H, 1] with sigmoid sunrise/sunset edges."""

    future_hours = future_hours_from_last_step(x, horizon, hour_sin_col, hour_cos_col)
    morning = torch.sigmoid((future_hours - sunrise) * sharpness)
    evening = 1.0 - torch.sigmoid((future_hours - sunset) * sharpness)
    return (morning * evening).unsqueeze(-1)


def per_step_night_mask(
    x: Tensor,
    horizon: int,
    hour_sin_col: int = HOUR_SIN_INDEX,
    hour_cos_col: int = HOUR_COS_INDEX,
) -> Tensor:
    """Build a causal per-step night mask for the forecast horizon.

    Night is defined as [18:00, 06:00).
    """

    future_hours = future_hours_from_last_step(x, horizon, hour_sin_col, hour_cos_col)
    night_mask = (future_hours >= 18.0) | (future_hours < 6.0)
    return night_mask.to(x.dtype).unsqueeze(-1)


def solar_elevation_degrees(
    timestamps,
    latitude_deg: float,
    longitude_deg: float,
    utc_offset_hours: float,
) -> np.ndarray:
    """Approximate solar elevation for naive local forecast timestamps."""

    raw = np.asarray(timestamps)
    shape = raw.shape
    ts = pd.DatetimeIndex(raw.reshape(-1))
    fractional_hour = (
        ts.hour.to_numpy(dtype=np.float64)
        + ts.minute.to_numpy(dtype=np.float64) / 60.0
        + ts.second.to_numpy(dtype=np.float64) / 3600.0
    )
    day_of_year = ts.dayofyear.to_numpy(dtype=np.float64)
    gamma = 2.0 * np.pi / 365.0 * (
        day_of_year - 1.0 + (fractional_hour - 12.0) / 24.0
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    minutes = fractional_hour * 60.0
    time_offset = (
        equation_of_time
        + 4.0 * float(longitude_deg)
        - 60.0 * float(utc_offset_hours)
    )
    true_solar_minutes = np.mod(minutes + time_offset, 1440.0)
    hour_angle = np.deg2rad(true_solar_minutes / 4.0 - 180.0)
    latitude = np.deg2rad(float(latitude_deg))
    cos_zenith = (
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
    )
    elevation = 90.0 - np.rad2deg(
        np.arccos(np.clip(cos_zenith, -1.0, 1.0))
    )
    return elevation.reshape(shape)


def solar_night_mask(
    timestamps,
    latitude_deg: float,
    longitude_deg: float,
    utc_offset_hours: float,
) -> np.ndarray:
    """Return ``True`` where the solar centre is at or below the horizon."""

    return solar_elevation_degrees(
        timestamps, latitude_deg, longitude_deg, utc_offset_hours
    ) <= 0.0


def solar_night_masks_for_windows(
    timestamps,
    starts,
    lookback: int,
    horizon: int,
    latitude_deg: float,
    longitude_deg: float,
    utc_offset_hours: float,
) -> np.ndarray:
    """Build ``[N,H,1]`` causal masks aligned with forecast target windows."""

    ts = np.asarray(timestamps)
    starts_arr = np.asarray(starts, dtype=np.int64)
    target_indices = (
        starts_arr[:, None]
        + int(lookback)
        + np.arange(int(horizon), dtype=np.int64)[None, :]
    )
    if target_indices.size and target_indices.max() >= len(ts):
        raise IndexError("forecast target window exceeds available timestamps")
    # Solar geometry is a deterministic function of the valid timestamp. Compute
    # it once per source row, then gather window targets; expanding timestamps
    # first needlessly creates N*H float64 intermediates for long horizons.
    per_timestamp_mask = solar_night_mask(
        ts, latitude_deg, longitude_deg, utc_offset_hours
    )
    return per_timestamp_mask[target_indices][..., None]


def apply_physical_projection(forecast: Tensor, night_mask: Tensor) -> Tensor:
    """Apply the shared non-negativity and zero-at-night projection."""

    night = night_mask.to(device=forecast.device, dtype=forecast.dtype)
    return (1.0 - night) * torch.relu(forecast)


def peak_power_mask(ac_target: Tensor) -> Tensor:
    """Select AC targets strictly above the 90th percentile of positive targets."""
    positive = ac_target[ac_target > 0]
    if positive.numel() == 0:
        return torch.zeros_like(ac_target, dtype=torch.bool)
    return ac_target > torch.quantile(positive, 0.90)


def comparison_metrics(
    y: Tensor,
    sapra_prediction: Tensor,
    backbone_prediction: Tensor,
    night_mask: Tensor,
) -> dict[str, float]:
    """Metrics for raw backbone, physics-only backbone, and full SAPRA."""

    night = night_mask.to(device=y.device).bool()
    day = ~night
    base_phys = apply_physical_projection(backbone_prediction, night)
    err = sapra_prediction - y
    err_base = backbone_prediction - y
    err_phys = base_phys - y

    peak = peak_power_mask(y)

    def masked_mae(error: Tensor, mask: Tensor) -> float:
        return float(error.abs()[mask].mean()) if mask.any() else 0.0

    def r2(prediction: Tensor) -> float:
        residual = ((prediction - y) ** 2).sum()
        total = ((y - y.mean()) ** 2).sum().clamp_min(1e-12)
        return float(1.0 - residual / total)

    return {
        "mae": float(err.abs().mean()),
        "mae_base": float(err_base.abs().mean()),
        "mae_base_phys": float(err_phys.abs().mean()),
        "rmse": float(torch.sqrt((err**2).mean())),
        "r2": r2(sapra_prediction),
        "r2_base_phys": r2(base_phys),
        "night_mae": masked_mae(err, night),
        "night_mae_base": masked_mae(err_base, night),
        "night_mae_base_phys": masked_mae(err_phys, night),
        "day_mae": masked_mae(err, day),
        "day_mae_base": masked_mae(err_base, day),
        "day_mae_base_phys": masked_mae(err_phys, day),
        "peak_mae": masked_mae(err, peak),
        "peak_mae_base": masked_mae(err_base, peak),
        "peak_mae_base_phys": masked_mae(err_phys, peak),
        "bias": float(err.mean()),
        "peak_bias": float(err[peak].mean()) if peak.any() else 0.0,
        "peak_underforecast_rate": float((err[peak] < 0).float().mean()) if peak.any() else 0.0,
    }


# The shipped adapters were trained with the fixed low-latitude window, so that
# is the default: scoring a model under a rule it was not trained with biases
# its metrics. Override with SAPRA_NIGHT_RULE=solar once models are retrained.
DEFAULT_NIGHT_RULE = os.environ.get("SAPRA_NIGHT_RULE", "clock")

CLOCK_NIGHT_START, CLOCK_NIGHT_END = 18.0, 6.0


def clock_night_masks_for_windows(timestamps, starts, lookback: int, horizon: int) -> np.ndarray:
    """``[N,H,1]`` masks for the fixed ``[18:00, 06:00)`` window.

    Mirrors :func:`solar_night_masks_for_windows` so the two rules are
    interchangeable, and matches :func:`per_step_night_mask` on contiguous
    hourly data (there the hour is re-derived from the last lookback step).
    """

    ts = np.asarray(timestamps)
    starts_arr = np.asarray(starts, dtype=np.int64)
    target_indices = (
        starts_arr[:, None]
        + int(lookback)
        + np.arange(int(horizon), dtype=np.int64)[None, :]
    )
    if target_indices.size and target_indices.max() >= len(ts):
        raise IndexError("forecast target window exceeds available timestamps")
    hours = np.asarray(pd.to_datetime(ts).hour, dtype=np.float32)
    night = (hours >= CLOCK_NIGHT_START) | (hours < CLOCK_NIGHT_END)
    return night[target_indices][..., None].astype(np.float32)


def night_masks_for_windows(rule, timestamps, starts, lookback, horizon,
                            latitude_deg=None, longitude_deg=None,
                            utc_offset_hours=None) -> np.ndarray:
    """Dispatch to the requested night rule.

    ``clock`` is the fixed low-latitude window the shipped adapters were trained
    with; ``solar`` is the latitude-general solar-elevation rule. Evaluating a
    model under a different rule than it was trained with biases its metrics, so
    callers should keep the two aligned.
    """

    if rule == "clock":
        return clock_night_masks_for_windows(timestamps, starts, lookback, horizon)
    if rule == "solar":
        if latitude_deg is None or longitude_deg is None or utc_offset_hours is None:
            raise ValueError("the solar rule needs latitude, longitude and utc offset")
        return solar_night_masks_for_windows(
            timestamps, starts, lookback, horizon,
            latitude_deg, longitude_deg, utc_offset_hours,
        )
    raise ValueError(f"unknown night rule: {rule!r} (expected 'clock' or 'solar')")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def print_metrics(epoch: int, train_loss: float, metrics: dict[str, float]) -> None:
    gain = (
        f" | val_gain={metrics['mae_gain_pct']:.2f}%"
        if "mae_gain_pct" in metrics
        else ""
    )
    print(
        f"epoch {epoch:03d} | "
        f"train_loss={train_loss:.6f} | "
        f"val_mae={metrics['mae']:.4f} | "
        f"val_rmse={metrics['rmse']:.4f} | "
        f"val_nmae={metrics['nmae']:.6f} | "
        f"val_r2={metrics['r2']:.4f}"
        f"{gain}"
    )


def print_metric_dict(metrics: dict[str, float]) -> None:
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


def print_regime_routes(metrics: dict[str, float]) -> None:
    print("\nRegime routing:")
    for name in ("night", "clear", "cloudy"):
        n = metrics.get(f"route_{name}_n", 0.0)
        if n <= 10:
            print(f"  {name:7s} (n={int(n):4d}): insufficient samples")
            continue
        e0 = metrics.get(f"route_{name}_e0", float("nan"))
        e1 = metrics.get(f"route_{name}_e1", float("nan"))
        e2 = metrics.get(f"route_{name}_e2", float("nan"))
        ent = metrics.get(f"route_{name}_entropy", float("nan"))
        print(
            f"  {name:7s} (n={int(n):4d}): "
            f"e0={e0:.3f} e1={e1:.3f} e2={e2:.3f} entropy={ent:.3f}"
        )
