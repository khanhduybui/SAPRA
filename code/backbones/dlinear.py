"""DLinear backbone (Zeng et al., 2023): trend-seasonal decomposition + linear heads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn

from backbones import register_backbone
from backbones.lstm import RevIN


class MovingAvg(nn.Module):
    """Moving average over time dimension with replication padding."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, L, D]
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, 0:1, :].repeat(1, pad_left, 1) if pad_left > 0 else x[:, :0, :]
        end = x[:, -1:, :].repeat(1, pad_right, 1) if pad_right > 0 else x[:, :0, :]
        x_pad = torch.cat([front, x, end], dim=1)
        x_t = x_pad.transpose(1, 2)
        out = self.avg(x_t).transpose(1, 2)
        return out


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


@dataclass(frozen=True)
class DLinearConfig:
    lookback: int
    horizon: int
    input_dim: int
    target_dim: int
    target_indices: tuple[int, ...] = ()
    kernel_size: int = 25
    individual: bool = False
    use_revin: bool = True

    def __post_init__(self) -> None:
        if self.lookback <= 0 or self.horizon <= 0:
            raise ValueError("lookback and horizon must be positive")
        if self.input_dim <= 0 or self.target_dim <= 0:
            raise ValueError("input_dim and target_dim must be positive")
        if self.kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        indices = self.resolved_target_indices()
        if len(indices) != self.target_dim:
            raise ValueError("target_indices length must equal target_dim")
        for idx in indices:
            if idx < 0 or idx >= self.input_dim:
                raise ValueError(f"target index {idx} is outside input_dim={self.input_dim}")

    def resolved_target_indices(self) -> tuple[int, ...]:
        if self.target_indices:
            return self.target_indices
        return tuple(range(self.target_dim))


class DLinearForecaster(nn.Module):
    """RevIN -> series decomposition -> two linear heads (seasonal + trend) -> sum.

    Shape:
        x: [batch, lookback, input_dim]
        output: [batch, horizon, target_dim]
    """

    def __init__(self, config: DLinearConfig) -> None:
        super().__init__()
        self.config = config
        self.target_indices = config.resolved_target_indices()

        self.revin = RevIN(config.input_dim) if config.use_revin else None
        self.decomp = SeriesDecomp(kernel_size=config.kernel_size)

        if config.individual:
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(config.lookback, config.horizon) for _ in range(config.input_dim)]
            )
            self.linear_trend = nn.ModuleList(
                [nn.Linear(config.lookback, config.horizon) for _ in range(config.input_dim)]
            )
        else:
            self.linear_seasonal = nn.Linear(config.lookback, config.horizon)
            self.linear_trend = nn.Linear(config.lookback, config.horizon)

    def _apply_per_channel(self, modules: nn.ModuleList, x: Tensor) -> Tensor:
        # x: [B, D, L] -> [B, D, H]
        outs = [modules[i](x[:, i, :]) for i in range(self.config.input_dim)]
        return torch.stack(outs, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1] != self.config.lookback or x.shape[2] != self.config.input_dim:
            raise ValueError(
                f"Expected x shape [B, {self.config.lookback}, {self.config.input_dim}], "
                f"got {tuple(x.shape)}"
            )

        if self.revin is not None:
            x_norm, mean, std = self.revin.normalize(x)
        else:
            x_norm = x
            mean = std = None

        seasonal, trend = self.decomp(x_norm)
        s_t = seasonal.transpose(1, 2)
        t_t = trend.transpose(1, 2)

        if self.config.individual:
            s_out = self._apply_per_channel(self.linear_seasonal, s_t)
            t_out = self._apply_per_channel(self.linear_trend, t_t)
        else:
            s_out = self.linear_seasonal(s_t)
            t_out = self.linear_trend(t_t)

        y_full = (s_out + t_out).transpose(1, 2)
        idx = torch.as_tensor(self.target_indices, device=y_full.device, dtype=torch.long)
        y = y_full.index_select(2, idx)

        if self.revin is not None:
            assert mean is not None and std is not None
            y = self.revin.denormalize_targets(y, mean, std, self.target_indices)
        return y


@register_backbone("DLinear")
def build_dlinear(
    *,
    lookback: int,
    horizon: int,
    input_dim: int,
    target_indices: Iterable[int],
    kernel_size: int = 25,
    individual: bool = False,
    use_revin: bool = True,
    **kwargs,
) -> DLinearForecaster:
    indices = tuple(target_indices)
    return DLinearForecaster(
        DLinearConfig(
            lookback=lookback,
            horizon=horizon,
            input_dim=input_dim,
            target_dim=len(indices),
            target_indices=indices,
            kernel_size=kernel_size,
            individual=individual,
            use_revin=use_revin,
        )
    )
