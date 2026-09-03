"""TSMixer backbone (Chen et al., 2023): all-MLP architecture with time + feature mixing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn

from backbones import register_backbone
from backbones.lstm import RevIN


class MixerBlock(nn.Module):
    """One TSMixer block: time-mixing MLP (along L) + feature-mixing MLP (along D), each with residual."""

    def __init__(
        self,
        lookback: int,
        input_dim: int,
        time_hidden: int,
        feat_hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm_time = nn.LayerNorm(input_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(lookback, time_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(time_hidden, lookback),
            nn.Dropout(dropout),
        )
        self.norm_feat = nn.LayerNorm(input_dim)
        self.feat_mlp = nn.Sequential(
            nn.Linear(input_dim, feat_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_hidden, input_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, L, D]
        h = self.norm_time(x)
        h_t = h.transpose(1, 2)
        h_t = self.time_mlp(h_t)
        x = x + h_t.transpose(1, 2)

        h = self.norm_feat(x)
        h = self.feat_mlp(h)
        x = x + h
        return x


@dataclass(frozen=True)
class TSMixerConfig:
    lookback: int
    horizon: int
    input_dim: int
    target_dim: int
    target_indices: tuple[int, ...] = ()
    num_blocks: int = 4
    time_hidden: int = 64
    feat_hidden: int = 64
    dropout: float = 0.1
    use_revin: bool = True

    def __post_init__(self) -> None:
        if self.lookback <= 0 or self.horizon <= 0:
            raise ValueError("lookback and horizon must be positive")
        if self.input_dim <= 0 or self.target_dim <= 0:
            raise ValueError("input_dim and target_dim must be positive")
        if self.num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if self.time_hidden <= 0 or self.feat_hidden <= 0:
            raise ValueError("hidden dims must be positive")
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


class TSMixerForecaster(nn.Module):
    """RevIN -> stacked MixerBlocks -> shared temporal projection L->H -> select targets.

    Shape:
        x: [batch, lookback, input_dim]
        output: [batch, horizon, target_dim]
    """

    def __init__(self, config: TSMixerConfig) -> None:
        super().__init__()
        self.config = config
        self.target_indices = config.resolved_target_indices()

        self.revin = RevIN(config.input_dim) if config.use_revin else None

        self.blocks = nn.Sequential(
            *[
                MixerBlock(
                    lookback=config.lookback,
                    input_dim=config.input_dim,
                    time_hidden=config.time_hidden,
                    feat_hidden=config.feat_hidden,
                    dropout=config.dropout,
                )
                for _ in range(config.num_blocks)
            ]
        )
        # Channel-shared temporal head: applied per channel via transpose
        self.head = nn.Linear(config.lookback, config.horizon)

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

        h = self.blocks(x_norm)
        y_full = self.head(h.transpose(1, 2)).transpose(1, 2)

        idx = torch.as_tensor(self.target_indices, device=y_full.device, dtype=torch.long)
        y = y_full.index_select(2, idx)

        if self.revin is not None:
            assert mean is not None and std is not None
            y = self.revin.denormalize_targets(y, mean, std, self.target_indices)
        return y


@register_backbone("TSMixer")
def build_tsmixer(
    *,
    lookback: int,
    horizon: int,
    input_dim: int,
    target_indices: Iterable[int],
    num_blocks: int = 4,
    time_hidden: int = 64,
    feat_hidden: int = 64,
    dropout: float = 0.1,
    use_revin: bool = True,
    **kwargs,
) -> TSMixerForecaster:
    indices = tuple(target_indices)
    return TSMixerForecaster(
        TSMixerConfig(
            lookback=lookback,
            horizon=horizon,
            input_dim=input_dim,
            target_dim=len(indices),
            target_indices=indices,
            num_blocks=num_blocks,
            time_hidden=time_hidden,
            feat_hidden=feat_hidden,
            dropout=dropout,
            use_revin=use_revin,
        )
    )
