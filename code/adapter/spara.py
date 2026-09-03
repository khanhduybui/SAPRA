"""SAPRA: Source-Aware Physics-Guided Residual Adaptation — Selective NWP-Guided Correction.

Post-hoc adapter with daily routing, source trust, and physical projection.
2 experts: Keep (identity) + Correct (NWP-guided). ~2,600 params.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional

from schema import (
    AC_TARGET_INDEX,
    DEFAULT_PEAK_CAPACITY,
    HOUR_COS_INDEX,
    HOUR_SIN_INDEX,
    MONTH_COS_INDEX,
    MONTH_SIN_INDEX,
    NWP_CLOUD_INDEX,
    NWP_GHI_INDEX,
    NWP_PRECIP_INDEX,
    NWP_TEMP_INDEX,
    REGIME_RADIATION_INDICES,
    SCADA_COLS,
)


@dataclass
class SapraConfig:
    horizon: int = 24
    target_dim: int = 2
    input_dim: int = 342

    # NWP
    nwp_start_col: int = 29
    nwp_vars_per_step: int = 13
    nwp_lead_times: int = 24
    nwp_ghi_idx: int = NWP_GHI_INDEX
    nwp_cloud_idx: int = NWP_CLOUD_INDEX
    nwp_temp_idx: int = NWP_TEMP_INDEX
    nwp_precip_idx: int = NWP_PRECIP_INDEX

    # Architecture
    daily_hidden: int = 32       # hidden dim for daily MLPs
    nano_hidden: int = 16         # hidden dim for hourly modulation MLP_nano
    regime_hidden: int = 32       # hidden dim for regime indicator MLP (4->32->8)

    # Indices
    scada_cols: int = SCADA_COLS
    ac_power_index: int = AC_TARGET_INDEX
    regime_radiation_indices: tuple[int, ...] = REGIME_RADIATION_INDICES
    hour_sin_index: int = HOUR_SIN_INDEX
    hour_cos_index: int = HOUR_COS_INDEX
    month_sin_index: int = MONTH_SIN_INDEX
    month_cos_index: int = MONTH_COS_INDEX
    peak_capacity: float = DEFAULT_PEAK_CAPACITY

    # Regularization
    # added to the gate logit; g=1 is the correct path, so a positive value
    # opens the gate slightly at init. The keep preference comes from L_keep.
    gate_bias_keep: float = 0.5
    residual_scale: float = 0.3  # gamma for delta
    dropout: float = 0.1


class SapraAdapter(nn.Module):
    """SAPRA: Daily selective correction with 2 experts (Keep + Correct)."""

    def __init__(self, config: SapraConfig):
        super().__init__()
        cfg = config
        H = cfg.horizon
        self.cfg = cfg
        self.horizon = H
        self.n_days = max(1, H // 24)
        self.hours_per_day = 24

        # ---- NWP -> Power calibrator ----
        self.nwp_linear = nn.Sequential(
            nn.Linear(cfg.nwp_vars_per_step, 16),
            nn.SiLU(),
            nn.Linear(16, cfg.target_dim),
        )

        # ---- Regime indicator MLP (from SCADA lookback) ----
        # Uses 4 engineered features -> embedding
        if cfg.regime_hidden > 0:
            self.regime_net = nn.Sequential(
                nn.Linear(4, cfg.regime_hidden),
                nn.SiLU(),
                nn.Linear(cfg.regime_hidden, 8),
            )
            regime_out = 8
        else:
            self.regime_net = None  # use raw 4 features
            regime_out = 4

        # ---- Daily context MLPs ----
        nwp_summary_dim = 6
        trend_dim = 3
        time_dim = 5
        daily_in = nwp_summary_dim + regime_out + trend_dim + time_dim  # 22 or 18
        self.daily_in = daily_in

        if cfg.daily_hidden > 0:
            self.daily_encoder = nn.Sequential(
                nn.Linear(daily_in, cfg.daily_hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
            )
            head_in = cfg.daily_hidden
        else:
            self.daily_encoder = None  # linear heads directly on z_day -> FASTER
            head_in = daily_in

        # Gate
        self.gate_head = nn.Linear(head_in, 1)
        self.register_buffer("gate_bias", torch.tensor(cfg.gate_bias_keep))

        # Source trust: lambda in [0,1] per target
        self.lambda_head = nn.Linear(head_in, cfg.target_dim)

        # Correction amplitude: A in [0, inf)
        self.amplitude_head = nn.Linear(head_in, cfg.target_dim)

        # ---- Hourly modulation: MLP_nano ----
        hourly_in = 8
        if cfg.nano_hidden > 0:
            self.nano_net = nn.Sequential(
                nn.Linear(hourly_in, cfg.nano_hidden),
                nn.SiLU(),
                nn.Linear(cfg.nano_hidden, cfg.target_dim),
            )
        else:
            self.nano_net = nn.Linear(hourly_in, cfg.target_dim)  # linear only

    # ------------------------------------------------------------------
    # NWP
    # ------------------------------------------------------------------
    def _extract_nwp(self, x: torch.Tensor) -> torch.Tensor:
        """Extract NWP from last SCADA step: [B, leads, vars]."""
        cfg = self.cfg
        origin = x[:, -1, cfg.nwp_start_col:
                     cfg.nwp_start_col + cfg.nwp_lead_times * cfg.nwp_vars_per_step]
        B = x.shape[0]
        nwp_grid = origin.reshape(B, cfg.nwp_lead_times, cfg.nwp_vars_per_step)
        return nwp_grid[:, :self.horizon, :]  # [B, H, V]

    def _calibrate_nwp(self, nwp: torch.Tensor) -> torch.Tensor:
        """Linear calibration: NWP vars -> power output."""
        B, H, V = nwp.shape
        return torch.clamp(
            self.nwp_linear(nwp.reshape(B * H, V)).reshape(B, H, -1),
            min=0.0,
        )

    # ------------------------------------------------------------------
    # Regime indicators
    # ------------------------------------------------------------------
    def _regime_features(self, x: torch.Tensor) -> torch.Tensor:
        """Engineered indicators from SCADA lookback: [B, 4].

        Note: x only contains the lookback window [B, L, C], not full L+H.
        """
        B = x.shape[0]
        cfg = self.cfg
        scada = x[:, :, :cfg.scada_cols]
        rad = scada[:, :, list(cfg.regime_radiation_indices)].mean(dim=-1)

        # 1. Daylight fraction
        p_day = (rad > 10).float().mean(dim=1, keepdim=True)

        # 2. Cloud variability
        rad_mean = rad.mean(dim=1, keepdim=True).clamp_min(1.0)
        rad_std = rad.std(dim=1, keepdim=True)
        p_cloud = (1.0 - rad_std / rad_mean).clamp(0, 1)

        # 3. Ramp intensity
        ac = scada[:, :, cfg.ac_power_index]
        ramp = (ac[:, 1:] - ac[:, :-1]).abs().mean(dim=1, keepdim=True)
        p_ramp = (ramp / cfg.peak_capacity).clamp(0, 1)

        # 4. Power level
        p_power = (ac.mean(dim=1, keepdim=True) / cfg.peak_capacity).clamp(0, 1)

        return torch.cat([p_day, p_cloud, p_ramp, p_power], dim=-1)

    # ------------------------------------------------------------------
    # Daily context
    # ------------------------------------------------------------------
    def _daily_context(self, nwp: torch.Tensor, y_base: torch.Tensor,
                        y_nwp: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Build daily context vector z_day: [B, n_days, D]."""
        cfg = self.cfg
        B = nwp.shape[0]
        D = self.n_days

        # Reshape to daily: [B, n_days, 24, V]
        nwp_d = nwp.reshape(B, D, self.hours_per_day, cfg.nwp_vars_per_step)
        yb_d = y_base.reshape(B, D, self.hours_per_day, cfg.target_dim)
        yn_d = y_nwp.reshape(B, D, self.hours_per_day, cfg.target_dim)

        # NWP daily summary (per day)
        ghi = nwp_d[:, :, :, cfg.nwp_ghi_idx]        # [B, D, 24]
        cloud = nwp_d[:, :, :, cfg.nwp_cloud_idx]    # [B, D, 24]
        temp = nwp_d[:, :, :, cfg.nwp_temp_idx]      # [B, D, 24]
        precip = nwp_d[:, :, :, cfg.nwp_precip_idx]  # [B, D, 24]

        nwp_summary = torch.stack([
            ghi.mean(dim=-1) / 1000.0,               # mean GHI
            ghi.std(dim=-1) / 1000.0,                # GHI variability
            cloud.mean(dim=-1) / 100.0,              # mean cloud
            cloud.max(dim=-1).values / 100.0,        # max cloud
            temp.mean(dim=-1) / 50.0,                # mean temp
            precip.max(dim=-1).values.clamp(0, 50) / 50.0,  # max precip
        ], dim=-1)  # [B, D, 6]

        # Disagreement between backbone and NWP
        disagreement = (yb_d - yn_d).abs().mean(dim=-1).mean(dim=-1, keepdim=True) / cfg.peak_capacity
        # Also max disagreement
        max_disagree = (yb_d - yn_d).abs().max(dim=-1).values.max(dim=-1).values.unsqueeze(-1) / cfg.peak_capacity
        # Correlation sign between base and NWP
        yb_flat = yb_d.reshape(B, D, -1)
        yn_flat = yn_d.reshape(B, D, -1)
        yb_std = yb_flat.std(dim=-1, keepdim=True).clamp_min(1.0)
        yn_std = yn_flat.std(dim=-1, keepdim=True).clamp_min(1.0)
        yb_mean = yb_flat.mean(dim=-1, keepdim=True)
        yn_mean = yn_flat.mean(dim=-1, keepdim=True)
        corr = ((yb_flat - yb_mean) * (yn_flat - yn_mean)).mean(dim=-1, keepdim=True)
        corr = corr / (yb_std * yn_std + 1e-6)

        # Regime embedding
        regime = self._regime_features(x)  # [B, 4]
        if self.regime_net is not None:
            regime_emb = self.regime_net(regime)  # [B, 8]
        else:
            regime_emb = regime  # [B, 4] raw
        regime_emb = regime_emb.unsqueeze(1).expand(-1, D, -1)  # [B, D, *]

        # Time features
        last_hour_sin = x[:, -1, cfg.hour_sin_index:cfg.hour_sin_index+1]  # [B, 1]
        last_hour_cos = x[:, -1, cfg.hour_cos_index:cfg.hour_cos_index+1]  # [B, 1]
        month_sin = x[:, -1, cfg.month_sin_index:cfg.month_sin_index+1]  # [B, 1]
        month_cos = x[:, -1, cfg.month_cos_index:cfg.month_cos_index+1]  # [B, 1]
        # Day offset in horizon
        day_idx = torch.arange(D, device=x.device, dtype=x.dtype).view(1, D, 1).expand(B, -1, -1)
        time_feats = torch.cat([
            last_hour_sin.unsqueeze(1).expand(-1, D, -1),
            last_hour_cos.unsqueeze(1).expand(-1, D, -1),
            month_sin.unsqueeze(1).expand(-1, D, -1),
            month_cos.unsqueeze(1).expand(-1, D, -1),
            day_idx / float(max(D, 1)),
        ], dim=-1)  # [B, D, 5]

        # Combine
        z_day = torch.cat([
            nwp_summary,
            regime_emb,
            disagreement, max_disagree, corr,
            time_feats,
        ], dim=-1)  # [B, D, 22]

        if self.daily_encoder is not None:
            z_enc = self.daily_encoder(z_day)
        else:
            z_enc = z_day
        return z_enc  # [B, D, head_in]

    # ------------------------------------------------------------------
    # Hourly modulation
    # ------------------------------------------------------------------
    def _hourly_modulation(self, nwp: torch.Tensor, y_base: torch.Tensor,
                            y_nwp: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """MLP_nano per hour: r_h ∈ [-1, 1]³."""
        cfg = self.cfg
        B, H, _ = nwp.shape

        # Future hours
        from utils import future_hours_from_last_step
        future_h = future_hours_from_last_step(
            x, H, cfg.hour_sin_index, cfg.hour_cos_index)  # [B, H]
        hour_rad = future_h * (2 * math.pi / 24.0)
        hour_sin = torch.sin(hour_rad)
        hour_cos = torch.cos(hour_rad)

        # Daylight mask
        daylight = torch.sigmoid((future_h - 5.5) / 0.9) * \
                   (1.0 - torch.sigmoid((future_h - 18.5) / 0.9))

        # NWP features per hour
        ghi_h = nwp[:, :, cfg.nwp_ghi_idx] / 1000.0
        cloud_h = nwp[:, :, cfg.nwp_cloud_idx] / 100.0
        precip_h = nwp[:, :, cfg.nwp_precip_idx].clamp(0, 20) / 20.0

        # Delta GHI
        ghi_padded = torch.cat([ghi_h[:, :1], ghi_h], dim=1)
        dghi_h = (ghi_h - ghi_padded[:, :-1])

        # Backbone vs NWP disagreement per hour
        disagree_h = (y_base - y_nwp).abs().mean(dim=-1) / cfg.peak_capacity

        # Stack hourly features
        m_h = torch.stack([
            ghi_h, cloud_h, precip_h, dghi_h,
            hour_sin, hour_cos,
            disagree_h, daylight,
        ], dim=-1)  # [B, H, 8]

        return self.nano_net(m_h)  # [B, H, target_dim]

    # ------------------------------------------------------------------
    # Physical projection
    # ------------------------------------------------------------------
    def _physical_projection(
        self,
        y_raw: torch.Tensor,
        x: torch.Tensor,
        night_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Night mask + ReLU → physically valid forecast."""
        from utils import apply_physical_projection, future_hours_from_last_step

        if night_mask is None:
            cfg = self.cfg
            H = y_raw.shape[1]
            future_h = future_hours_from_last_step(
                x, H, cfg.hour_sin_index, cfg.hour_cos_index
            )
            m_night = ((future_h >= 18.0) | (future_h < 6.0)).unsqueeze(-1)
        else:
            m_night = night_mask.to(device=y_raw.device).bool()
        return apply_physical_projection(y_raw, m_night), m_night.to(y_raw.dtype)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        y_base: torch.Tensor,
        night_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            x:      [B, L+H, C] or [B, L, C]  SCADA+NWP window
            y_base: [B, H, T]  backbone forecast

        Returns:
            y_pred:       [B, H, T]  physically projected forecast
            y_raw:        [B, H, T]  before projection
            gate:         [B, n_days, 1]     correction gate
            lambda_val:   [B, n_days, T]     source trust
            amplitude:    [B, n_days, T]     correction amplitude
        """
        B, H, T = y_base.shape
        device = x.device
        cfg = self.cfg


        # 1. NWP
        nwp = self._extract_nwp(x)                    # [B, H, V]
        y_nwp = self._calibrate_nwp(nwp)               # [B, H, T]

        # 2. Daily context
        z_day = self._daily_context(nwp, y_base, y_nwp, x)  # [B, n_days, daily_hidden]

        # 3. Daily decisions
        gate_logit = self.gate_head(z_day)              # [B, n_days, 1]
        gate = torch.sigmoid(gate_logit + self.gate_bias)

        lambda_raw = self.lambda_head(z_day)             # [B, n_days, T]
        lambda_val = torch.sigmoid(lambda_raw)

        amp_raw = self.amplitude_head(z_day)             # [B, n_days, T]
        amplitude = F.softplus(amp_raw) + 0.01           # always > 0

        # 4. Hourly modulation
        r_h = self._hourly_modulation(nwp, y_base, y_nwp, x)  # [B, H, T]

        # 5. Broadcast daily -> hourly
        D = self.n_days
        P = self.hours_per_day
        gate_h = gate.reshape(B, D, 1, 1).expand(-1, -1, P, -1).reshape(B, H, 1)
        lambda_h = lambda_val.reshape(B, D, 1, T).expand(-1, -1, P, -1).reshape(B, H, T)
        amp_h = amplitude.reshape(B, D, 1, T).expand(-1, -1, P, -1).reshape(B, H, T)

        # 6. Scale factor
        d_nwp = torch.sigmoid((nwp[:, :, cfg.nwp_ghi_idx:cfg.nwp_ghi_idx+1] - 50) / 10)
        s_h = torch.maximum(
            torch.maximum(y_base.abs(), y_nwp.abs()),
            0.04 * cfg.peak_capacity * d_nwp
        )

        # 7. Correction expert
        delta_h = cfg.residual_scale * amp_h * torch.tanh(r_h) * s_h
        E_corr = lambda_h * y_base + (1.0 - lambda_h) * y_nwp + delta_h

        # 8. Selective correction
        y_raw = y_base + gate_h * (E_corr - y_base)

        # 9. Physical projection
        y_pred, m_night = self._physical_projection(y_raw, x, night_mask)

        return SapraOutput(
            y_pred=y_pred,
            y_raw=y_raw,
            gate=gate,
            lambda_val=lambda_val,
            amplitude=amplitude,
            y_nwp=y_nwp,
            m_night=m_night,
        )


@dataclass
class SapraOutput:
    y_pred: torch.Tensor       # [B, H, T]  final forecast
    y_raw: torch.Tensor        # [B, H, T]  before projection
    gate: torch.Tensor         # [B, D, 1]  correction gate
    lambda_val: torch.Tensor   # [B, D, T]  source trust
    amplitude: torch.Tensor    # [B, D, T]  correction amplitude
    y_nwp: torch.Tensor        # [B, H, T]  calibrated NWP
    m_night: torch.Tensor      # [B, H, 1]  night mask
