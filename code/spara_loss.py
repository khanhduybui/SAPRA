"""SAPRA loss: peak-weighted pinball + L1 anchor + night raw penalty + keep prior."""

import torch

from schema import DEFAULT_PEAK_CAPACITY, HOUR_COS_INDEX, HOUR_SIN_INDEX
from utils import apply_physical_projection


def spara_loss(y_raw, y, y_base, gate, x_scada,
                Ppeak=DEFAULT_PEAK_CAPACITY, eps=1e-6, tau=0.90,
                peak_thr=0.70, peak_temp=0.04,
                peak_weight=4.0, l1_weight=0.25,
                night_raw_weight=0.05, keep_prior_weight=0.01,
                hour_sin_index=HOUR_SIN_INDEX,
                hour_cos_index=HOUR_COS_INDEX,
                night_mask=None):
    """
    Args:
        y_raw:    [B, H, T]  pre-projection output
        y:        [B, H, T]  ground truth
        y_base:   [B, H, T]  backbone forecast
        gate:     [B, n_days, 1]  daily correction gate

    Returns:
        total_loss, y_hat, loss_parts
    """
    from utils import future_hours_from_last_step

    if night_mask is None:
        future_h = future_hours_from_last_step(
            x_scada, y_raw.shape[1], hour_sin_index, hour_cos_index
        )
        m_night = ((future_h >= 18.0) | (future_h < 6.0)).to(y_raw.dtype).unsqueeze(-1)
    else:
        m_night = night_mask.to(device=y_raw.device, dtype=y_raw.dtype)

    # Physical projection
    y_hat = apply_physical_projection(y_raw, m_night)
    m_day = 1.0 - m_night

    # Soft peak emphasis
    y_norm = y / max(float(Ppeak), 1.0)
    m_peak = torch.sigmoid((y_norm - peak_thr) / peak_temp)
    weight = m_day * (1.0 + peak_weight * m_peak)

    # Peak-weighted pinball
    e = y - y_hat
    pinball = torch.maximum(tau * e, (tau - 1.0) * e)
    L_forecast = (weight * pinball / Ppeak).sum() / (weight.sum() + eps)

    # L1 anchor
    L_l1 = torch.mean(torch.abs(y_hat - y) / Ppeak)

    # The reported runs divide by 1000 in the native power unit:
    # 1000 W at Site VN and 1000 kW at DKASC.
    night_mask = m_night.expand_as(y_raw)
    L_night_raw = (
        night_mask * (torch.relu(y_raw) / 1000.0) ** 2
    ).sum() / (night_mask.sum() + eps)

    # Keep prior: lightly penalize high gate (encourage keeping backbone)
    if keep_prior_weight > 0:
        L_keep = torch.mean(gate)
    else:
        L_keep = torch.tensor(0.0, device=y.device)

    total = (L_forecast
             + l1_weight * L_l1
             + night_raw_weight * L_night_raw
             + keep_prior_weight * L_keep)

    parts = {
        "L_total": total.detach(),
        "L_forecast": L_forecast.detach(),
        "L_l1": L_l1.detach(),
        "L_night": L_night_raw.detach(),
        "L_keep": L_keep.detach() if isinstance(L_keep, torch.Tensor) else L_keep,
    }

    return total, y_hat, parts
