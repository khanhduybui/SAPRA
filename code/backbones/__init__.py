"""Backbone registry for Solar Forecasting v5."""

from __future__ import annotations

from typing import Callable, Iterable

BACKBONE_REGISTRY: dict[str, Callable] = {}


def register_backbone(name: str):
    def decorator(factory_fn: Callable):
        BACKBONE_REGISTRY[name] = factory_fn
        return factory_fn
    return decorator


def build_backbone(
    name: str,
    *,
    lookback: int,
    horizon: int,
    input_dim: int,
    target_indices: Iterable[int],
    **kwargs,
):
    if name not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone: {name}. Available: {list(BACKBONE_REGISTRY.keys())}"
        )
    return BACKBONE_REGISTRY[name](
        lookback=lookback,
        horizon=horizon,
        input_dim=input_dim,
        target_indices=target_indices,
        **kwargs,
    )


from backbones.lstm import build_lstm  # noqa: E402, F401
from backbones.dlinear import build_dlinear  # noqa: E402, F401
from backbones.itransformer import build_itransformer  # noqa: E402, F401
from backbones.timekan import build_timekan  # noqa: E402, F401
from backbones.tsmixer import build_tsmixer  # noqa: E402, F401
from backbones.nhits import build_nhits  # noqa: E402, F401
