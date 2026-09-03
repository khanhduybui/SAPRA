"""TimeKAN backbone (Huang et al., 2025): multi-scale decomposition + KAN per scale.

Lightweight Chebyshev-polynomial KAN approximation rather than B-spline KAN, which keeps
the layer fully deterministic and fast on GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch import Tensor, nn

from backbones import register_backbone
from backbones.lstm import RevIN


class ChebyKANLayer(nn.Module):
    """Chebyshev-polynomial KAN layer: y_j = sum_i sum_k coeff[i,j,k] * T_k(tanh(x_i))."""

    def __init__(self, in_dim: int, out_dim: int, degree: int = 4) -> None:
        super().__init__()
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.degree = degree
        self.coeffs = nn.Parameter(torch.empty(in_dim, out_dim, degree + 1))
        nn.init.normal_(self.coeffs, mean=0.0, std=1.0 / (in_dim * (degree + 1)) ** 0.5)

    def forward(self, x: Tensor) -> Tensor:
        x_t = torch.tanh(x).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(x_t)
        ks = torch.arange(self.degree + 1, device=x.device, dtype=x.dtype)
        cheb = torch.cos(theta.unsqueeze(-1) * ks)
        # cheb: [..., in_dim, degree+1]; coeffs: [in_dim, out_dim, degree+1]
        out = torch.einsum("...id,iod->...o", cheb, self.coeffs)
        return out


class KANBlock(nn.Module):
    """Two-layer KAN with linear residual: stable proxy for the original spline KAN."""

    def __init__(self, dim: int, hidden_dim: int, degree: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.kan1 = ChebyKANLayer(dim, hidden_dim, degree=degree)
        self.kan2 = ChebyKANLayer(hidden_dim, dim, degree=degree)
        self.linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = self.kan2(self.kan1(h))
        h = self.dropout(h)
        return x + h + self.linear(x)


@dataclass(frozen=True)
class TimeKANConfig:
    lookback: int
    horizon: int
    input_dim: int
    target_dim: int
    target_indices: tuple[int, ...] = ()
    d_model: int = 96
    hidden_dim: int = 128
    num_layers: int = 2
    degree: int = 4
    scales: tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.1
    use_revin: bool = True

    def __post_init__(self) -> None:
        if self.lookback <= 0 or self.horizon <= 0:
            raise ValueError("lookback and horizon must be positive")
        if self.input_dim <= 0 or self.target_dim <= 0:
            raise ValueError("input_dim and target_dim must be positive")
        if not self.scales:
            raise ValueError("scales must be non-empty")
        for s in self.scales:
            if s < 1:
                raise ValueError("scale factors must be >= 1")
        if self.degree < 1:
            raise ValueError("degree must be >= 1")
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")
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


class TimeKANForecaster(nn.Module):
    """RevIN -> multi-scale avg pooling -> per-scale embedding + KAN blocks -> sum -> linear head.

    Each scale operates on variate tokens (channel-as-token, like iTransformer) so the KAN
    block sees the full downsampled lookback per variate.

    Shape:
        x: [batch, lookback, input_dim]
        output: [batch, horizon, target_dim]
    """

    def __init__(self, config: TimeKANConfig) -> None:
        super().__init__()
        self.config = config
        self.target_indices = config.resolved_target_indices()

        self.revin = RevIN(config.input_dim) if config.use_revin else None

        self.scale_embeds = nn.ModuleList()
        self.scale_blocks = nn.ModuleList()
        self.scale_lengths: list[int] = []
        for scale in config.scales:
            scaled_len = max(1, config.lookback // scale)
            self.scale_lengths.append(scaled_len)
            self.scale_embeds.append(nn.Linear(scaled_len, config.d_model))
            blocks = nn.Sequential(
                *[
                    KANBlock(
                        dim=config.d_model,
                        hidden_dim=config.hidden_dim,
                        degree=config.degree,
                        dropout=config.dropout,
                    )
                    for _ in range(config.num_layers)
                ]
            )
            self.scale_blocks.append(blocks)

        self.scale_weight = nn.Parameter(torch.zeros(len(config.scales)))
        self.head = nn.Linear(config.d_model, config.horizon)

    def _downsample(self, x: Tensor, scale: int, target_len: int) -> Tensor:
        # x: [B, L, D]. Average pool over time dim.
        if scale == 1:
            return x
        x_t = x.transpose(1, 2)
        pooled = nn.functional.adaptive_avg_pool1d(x_t, target_len)
        return pooled.transpose(1, 2)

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

        weights = torch.softmax(self.scale_weight, dim=0)
        merged: Tensor | None = None
        for i, scale in enumerate(self.config.scales):
            x_s = self._downsample(x_norm, scale, self.scale_lengths[i])
            tokens = self.scale_embeds[i](x_s.transpose(1, 2))
            tokens = self.scale_blocks[i](tokens)
            scaled = tokens * weights[i]
            merged = scaled if merged is None else merged + scaled

        assert merged is not None
        idx = torch.as_tensor(self.target_indices, device=merged.device, dtype=torch.long)
        target_tokens = merged.index_select(1, idx)
        y = self.head(target_tokens).transpose(1, 2)

        if self.revin is not None:
            assert mean is not None and std is not None
            y = self.revin.denormalize_targets(y, mean, std, self.target_indices)
        return y


@register_backbone("TimeKAN")
def build_timekan(
    *,
    lookback: int,
    horizon: int,
    input_dim: int,
    target_indices: Iterable[int],
    d_model: int = 96,
    hidden_dim: int = 128,
    num_layers: int = 2,
    degree: int = 4,
    scales: Iterable[int] = (1, 2, 4),
    dropout: float = 0.1,
    use_revin: bool = True,
    **kwargs,
) -> TimeKANForecaster:
    indices = tuple(target_indices)
    return TimeKANForecaster(
        TimeKANConfig(
            lookback=lookback,
            horizon=horizon,
            input_dim=input_dim,
            target_dim=len(indices),
            target_indices=indices,
            d_model=d_model,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            degree=degree,
            scales=tuple(scales),
            dropout=dropout,
            use_revin=use_revin,
        )
    )
