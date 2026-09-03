"""Deterministic LSTM backbone for solar forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn

from backbones import register_backbone


class RevIN(nn.Module):
    """Reversible instance normalization over the lookback dimension."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
        x_norm = (x - mean) / std
        return x_norm * self.gamma + self.beta, mean, std

    def denormalize_targets(
        self,
        y: Tensor,
        mean: Tensor,
        std: Tensor,
        target_indices: tuple[int, ...],
    ) -> Tensor:
        idx = torch.as_tensor(target_indices, device=y.device, dtype=torch.long)
        gamma = self.gamma[..., idx].clamp_min(self.eps)
        beta = self.beta[..., idx]
        target_mean = mean[..., idx]
        target_std = std[..., idx]
        return ((y - beta) / gamma) * target_std + target_mean


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int
    horizon: int
    input_dim: int
    target_dim: int
    target_indices: tuple[int, ...] = ()
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    bidirectional: bool = False
    use_revin: bool = True

    def __post_init__(self) -> None:
        if self.lookback <= 0:
            raise ValueError("lookback must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.target_dim <= 0:
            raise ValueError("target_dim must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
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


class LSTMForecaster(nn.Module):
    """Encoder LSTM + linear head with RevIN.

    Shape:
        x: [batch, lookback, input_dim]
        output: [batch, horizon, target_dim]
    """

    def __init__(self, config: LSTMConfig) -> None:
        super().__init__()
        self.config = config
        self.target_indices = config.resolved_target_indices()

        self.revin = RevIN(config.input_dim) if config.use_revin else None

        self.encoder = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )

        encoder_out_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.head = nn.Linear(encoder_out_dim, config.horizon * config.target_dim)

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

        outputs, _ = self.encoder(x_norm)
        last = outputs[:, -1, :]
        y = self.head(last).view(x.shape[0], self.config.horizon, self.config.target_dim)

        if self.revin is not None:
            assert mean is not None and std is not None
            y = self.revin.denormalize_targets(y, mean, std, self.target_indices)
        return y


@register_backbone("LSTM")
def build_lstm(
    *,
    lookback: int,
    horizon: int,
    input_dim: int,
    target_indices: Iterable[int],
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.1,
    bidirectional: bool = False,
    use_revin: bool = True,
    **kwargs,
) -> LSTMForecaster:
    indices = tuple(target_indices)
    return LSTMForecaster(
        LSTMConfig(
            lookback=lookback,
            horizon=horizon,
            input_dim=input_dim,
            target_dim=len(indices),
            target_indices=indices,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            use_revin=use_revin,
        )
    )
