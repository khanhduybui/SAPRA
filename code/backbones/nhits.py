"""N-HiTS backbone: Neural Hierarchical Interpolation for Time Series.

Pure MLP architecture with hierarchical interpolation.
No RNN, no attention — complements existing backbones perfectly.
Uses doubly residual stacking: each block predicts backcast+forecast,
subtracts backcast, accumulates forecast.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Iterable

from backbones import register_backbone


@dataclass
class NHiTSConfig:
    lookback: int = 24
    horizon: int = 24
    input_dim: int = 29
    target_dim: int = 2
    num_stacks: int = 3
    num_blocks_per_stack: int = 2
    hidden_dim: int = 128
    dropout: float = 0.1
    pooling_kernel_sizes: tuple = (4, 2, 1)
    use_revin: bool = True


class RevIN(nn.Module):
    """Reversible Instance Normalization with target-aware denorm."""

    def __init__(self, num_features: int, target_dim: int = 2, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.target_dim = target_dim
        self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_features))
        self.out_gamma = nn.Parameter(torch.ones(1, 1, target_dim))
        self.out_beta = nn.Parameter(torch.zeros(1, 1, target_dim))

    def forward(self, x, mode: str):
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.std = x.std(dim=1, keepdim=True).detach()
            return (x - self.mean) / (self.std + self.eps)
        elif mode == "denorm":
            # Use separate gamma/beta for output (different dims)
            return x * self.out_gamma + self.out_beta


class NHiTSBlock(nn.Module):
    """One N-HiTS block: MLP -> backcast + forecast."""

    def __init__(self, in_dim, hidden_dim, backcast_dim, forecast_dim, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        self.backcast_head = nn.Linear(hidden_dim, backcast_dim)
        self.forecast_head = nn.Linear(hidden_dim, forecast_dim)

    def forward(self, x):
        h = self.mlp(x)
        return self.backcast_head(h), self.forecast_head(h)


class NHiTSStack(nn.Module):
    """One stack: multiple blocks, doubly residual, accumulated forecast."""

    def __init__(self, lookback, horizon, input_dim, target_dim, hidden_dim,
                 num_blocks, pool_size, dropout=0.1):
        super().__init__()
        self.pool_size = pool_size
        self.pooled_lb = lookback // pool_size
        self.pooled_h = horizon // pool_size

        in_dim = self.pooled_lb * input_dim
        backcast_dim = in_dim
        forecast_dim = self.pooled_h * target_dim

        self.blocks = nn.ModuleList([
            NHiTSBlock(in_dim, hidden_dim, backcast_dim, forecast_dim, dropout)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        residual = x
        total_forecast = 0.0
        for blk in self.blocks:
            backcast, forecast = blk(residual)
            residual = residual - backcast
            total_forecast = total_forecast + forecast
        return total_forecast


class NHiTSForecaster(nn.Module):
    """N-HiTS: Pure MLP + hierarchical interpolation."""

    def __init__(self, config: NHiTSConfig):
        super().__init__()
        cfg = config
        self.config = cfg
        self.lookback = cfg.lookback
        self.horizon = cfg.horizon

        if cfg.use_revin:
            self.revin = RevIN(cfg.input_dim, target_dim=cfg.target_dim)

        self.stacks = nn.ModuleList()
        for i in range(cfg.num_stacks):
            pool_size = cfg.pooling_kernel_sizes[min(i, len(cfg.pooling_kernel_sizes) - 1)]
            self.stacks.append(NHiTSStack(
                lookback=cfg.lookback, horizon=cfg.horizon,
                input_dim=cfg.input_dim, target_dim=cfg.target_dim,
                hidden_dim=cfg.hidden_dim, num_blocks=cfg.num_blocks_per_stack,
                pool_size=pool_size, dropout=cfg.dropout,
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        if self.config.use_revin:
            x = self.revin(x, mode="norm")

        total = 0.0
        for stack in self.stacks:
            pool = stack.pool_size
            if pool > 1:
                x_p = F.avg_pool1d(x.transpose(1, 2), kernel_size=pool).transpose(1, 2)
            else:
                x_p = x
            x_flat = x_p.reshape(B, -1)
            y_flat = stack(x_flat)
            # Interpolate to full horizon
            y_up = F.interpolate(
                y_flat.reshape(B, self.config.target_dim, -1),
                size=self.horizon, mode='linear', align_corners=False,
            ).reshape(B, self.horizon * self.config.target_dim)
            total = total + y_up

        y = total.reshape(B, self.horizon, self.config.target_dim)

        if self.config.use_revin:
            y = self.revin(y, mode="denorm")

        return y


@register_backbone("NHiTS")
def build_nhits(
    *,
    lookback: int, horizon: int, input_dim: int,
    target_indices: Iterable[int],
    num_stacks: int = 3, num_blocks_per_stack: int = 2,
    hidden_dim: int = 128, dropout: float = 0.1,
    pooling_kernel_sizes: Iterable[int] = (4, 2, 1),
    use_revin: bool = True,
    **kwargs,
) -> NHiTSForecaster:
    return NHiTSForecaster(NHiTSConfig(
        lookback=lookback, horizon=horizon, input_dim=input_dim,
        target_dim=len(tuple(target_indices)),
        num_stacks=num_stacks, num_blocks_per_stack=num_blocks_per_stack,
        hidden_dim=hidden_dim, dropout=dropout,
        pooling_kernel_sizes=tuple(pooling_kernel_sizes),
        use_revin=use_revin,
    ))
