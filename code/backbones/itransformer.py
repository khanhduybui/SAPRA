"""iTransformer backbone (Liu et al., 2024): variates as tokens, attention across channels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn

from backbones import register_backbone
from backbones.lstm import RevIN


@dataclass(frozen=True)
class ITransformerConfig:
    lookback: int
    horizon: int
    input_dim: int
    target_dim: int
    target_indices: tuple[int, ...] = ()
    d_model: int = 128
    n_heads: int = 4
    num_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    use_revin: bool = True

    def __post_init__(self) -> None:
        if self.lookback <= 0 or self.horizon <= 0:
            raise ValueError("lookback and horizon must be positive")
        if self.input_dim <= 0 or self.target_dim <= 0:
            raise ValueError("input_dim and target_dim must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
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


class ITransformerForecaster(nn.Module):
    """RevIN -> embed each variate's lookback -> Transformer encoder over variate tokens -> linear head.

    Shape:
        x: [batch, lookback, input_dim]
        output: [batch, horizon, target_dim]
    """

    def __init__(self, config: ITransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.target_indices = config.resolved_target_indices()

        self.revin = RevIN(config.input_dim) if config.use_revin else None

        self.embedding = nn.Linear(config.lookback, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.encoder_norm = nn.LayerNorm(config.d_model)

        self.head = nn.Linear(config.d_model, config.horizon)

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

        # tokens: each variate's full lookback becomes a token
        tokens = self.embedding(x_norm.transpose(1, 2))
        tokens = self.embedding_dropout(tokens)
        encoded = self.encoder_norm(self.encoder(tokens))

        idx = torch.as_tensor(self.target_indices, device=encoded.device, dtype=torch.long)
        target_tokens = encoded.index_select(1, idx)
        y = self.head(target_tokens).transpose(1, 2)

        if self.revin is not None:
            assert mean is not None and std is not None
            y = self.revin.denormalize_targets(y, mean, std, self.target_indices)
        return y


@register_backbone("iTransformer")
def build_itransformer(
    *,
    lookback: int,
    horizon: int,
    input_dim: int,
    target_indices: Iterable[int],
    d_model: int = 128,
    n_heads: int = 4,
    num_layers: int = 2,
    d_ff: int = 256,
    dropout: float = 0.1,
    use_revin: bool = True,
    **kwargs,
) -> ITransformerForecaster:
    indices = tuple(target_indices)
    return ITransformerForecaster(
        ITransformerConfig(
            lookback=lookback,
            horizon=horizon,
            input_dim=input_dim,
            target_dim=len(indices),
            target_indices=indices,
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            use_revin=use_revin,
        )
    )
