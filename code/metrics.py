"""Evaluation metrics for solar forecasting."""

from __future__ import annotations

import torch
from torch import Tensor

from utils import per_step_night_mask


def compute_metrics(pred: Tensor, target: Tensor, peak_capacity: float) -> dict[str, float]:
    error = pred - target
    mae = error.abs().mean()
    rmse = torch.sqrt((error.square()).mean())
    nmae = mae / peak_capacity
    ss_res = error.square().sum()
    ss_tot = (target - target.mean()).square().sum().clamp_min(1e-8)
    r2 = 1.0 - ss_res / ss_tot
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "nmae": float(nmae),
        "r2": float(r2),
    }


def normalized_route_entropy(route_weights: Tensor) -> float:
    """Normalized entropy of a routing distribution; 1 = uniform, 0 = one-hot."""
    safe = route_weights.clamp_min(1e-8)
    safe = safe / safe.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    entropy = -(safe * torch.log(safe.clamp_min(1e-8))).sum(dim=-1).mean()
    max_entropy = torch.log(
        torch.tensor(float(route_weights.shape[-1]), dtype=route_weights.dtype)
    )
    return float(entropy / max_entropy.clamp_min(1e-8))


def compute_solar_metrics(
    pred: Tensor,
    target: Tensor,
    x: Tensor,
    hour_sin_col: int = 25,
    hour_cos_col: int = 26,
) -> dict[str, float]:
    ac_pred = pred[:, :, 0]
    ac_target = target[:, :, 0]
    night_mask = per_step_night_mask(x, pred.shape[1], hour_sin_col, hour_cos_col).squeeze(-1).bool()

    metrics: dict[str, float] = {}
    if night_mask.sum() > 0:
        night_pred = ac_pred[night_mask]
        night_target = ac_target[night_mask]
        metrics["night_violation_rate"] = float((night_pred > 1000.0).float().mean())
        metrics["night_mae"] = float((night_pred - night_target).abs().mean())
    day_mask = ~night_mask
    if day_mask.sum() > 0:
        day_pred = ac_pred[day_mask]
        day_target = ac_target[day_mask]
        metrics["day_mae"] = float((day_pred - day_target).abs().mean())

    threshold = torch.quantile(ac_target.flatten(), 0.90)
    peak_mask = ac_target >= threshold
    if peak_mask.sum() > 0:
        under = torch.relu(ac_target[peak_mask] - ac_pred[peak_mask])
        metrics["peak_under_mae"] = float(under.mean())
        metrics["peak_mae"] = float(
            (ac_pred[peak_mask] - ac_target[peak_mask]).abs().mean()
        )
    return metrics


def regime_routing_metrics(
    x: Tensor,
    route_weights: Tensor,
    rad_mean_col: int = 0,
    rad_std_col: int = 3,
) -> dict[str, float]:
    recent_rad = x[:, -6:, rad_mean_col].mean(dim=1)
    recent_rad_std = x[:, -6:, rad_std_col].mean(dim=1)

    masks = {
        "night": recent_rad < 5.0,
        "clear": (recent_rad >= 50.0) & (recent_rad_std < 30.0),
        "cloudy": recent_rad_std >= 30.0,
    }

    metrics: dict[str, float] = {}
    for name, mask in masks.items():
        metrics[f"route_{name}_n"] = float(mask.sum())
        if mask.sum() <= 10:
            continue
        route_mean = route_weights[mask].mean(dim=0)
        for idx, value in enumerate(route_mean.tolist()):
            metrics[f"route_{name}_e{idx}"] = float(value)
        metrics[f"route_{name}_entropy"] = normalized_route_entropy(
            route_weights[mask]
        )
    return metrics


def forecast_routing_metrics(
    x: Tensor,
    route_weights: Tensor,
    hour_sin_col: int = 25,
    hour_cos_col: int = 26,
) -> dict[str, float]:
    """Route summaries over forecast-step night/day masks.

    For temporal routing, ``route_weights`` has shape [N, H, E]. For global
    routing the metric is intentionally empty because sample-level regime
    summaries already cover that case.
    """

    if route_weights.ndim != 3:
        return {}

    night_mask = per_step_night_mask(
        x,
        route_weights.shape[1],
        hour_sin_col,
        hour_cos_col,
    ).squeeze(-1).bool()
    masks = {
        "forecast_night": night_mask,
        "forecast_day": ~night_mask,
    }

    metrics: dict[str, float] = {}
    for name, mask in masks.items():
        metrics[f"route_{name}_n"] = float(mask.sum())
        if mask.sum() <= 10:
            continue
        selected = route_weights[mask]
        route_mean = selected.mean(dim=0)
        for idx, value in enumerate(route_mean.tolist()):
            metrics[f"route_{name}_e{idx}"] = float(value)
        metrics[f"route_{name}_entropy"] = normalized_route_entropy(selected)
    return metrics
