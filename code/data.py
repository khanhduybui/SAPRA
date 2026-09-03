"""Dataset loading and splitting for solar forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from schema import (
    RADIATION_COLUMNS,
    TARGET_COLUMNS,
    drop_auxiliary_columns,
    radiation_indices as resolve_radiation_indices,
    target_indices as resolve_target_indices,
    time_feature_indices,
    year_split_starts,
)


@dataclass(frozen=True)
class SplitData:
    train: Dataset
    val: Dataset
    test: Dataset
    columns: list[str]
    target_indices: tuple[int, ...]
    radiation_indices: tuple[int, ...]
    peak_capacity: float
    hour_sin_index: int
    hour_cos_index: int
    month_sin_index: int
    month_cos_index: int
    peak_threshold: float
    max_radiation: float


class WindowDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Chronological sliding-window dataset."""

    def __init__(
        self,
        values: np.ndarray,
        starts: np.ndarray,
        lookback: int,
        horizon: int,
        target_indices: tuple[int, ...],
    ) -> None:
        self.values = values.astype(np.float32, copy=False)
        self.starts = starts.astype(np.int64, copy=False)
        self.lookback = lookback
        self.horizon = horizon
        self.target_indices = target_indices

    def __len__(self) -> int:
        return int(self.starts.shape[0])

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        start = int(self.starts[idx])
        x = self.values[start : start + self.lookback]
        future = self.values[
            start + self.lookback : start + self.lookback + self.horizon
        ]
        y = self.values[
            start + self.lookback : start + self.lookback + self.horizon,
            self.target_indices,
        ]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(future)


def load_split_data(
    csv_path: Path,
    lookback: int,
    horizon: int,
    bounded_output: bool = False,
    split_by_year: bool = False,
) -> SplitData:
    df = pd.read_csv(csv_path)
    df = drop_auxiliary_columns(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=0).reset_index(drop=True)

    # is_synthetic is informational only — drop it from features so the model
    # doesn't see it. Window filtering by synthetic was rolled back: it removed
    # ~32% of 2025 training windows for marginal label-quality gain.
    columns = list(df.columns)
    values = df.to_numpy(dtype=np.float32)

    target_indices = resolve_target_indices(columns)
    radiation_indices = resolve_radiation_indices(columns)
    hour_sin_index, hour_cos_index, month_sin_index, month_cos_index = (
        time_feature_indices(columns)
    )

    train_starts, val_starts, test_starts = year_split_starts(
        len(df), lookback, horizon, split_by_year=split_by_year
    )

    train_target_values = values[:, target_indices][
        : train_starts[-1] + lookback + horizon
    ]
    peak_capacity = float(np.nanmax(train_target_values))
    peak_capacity = max(peak_capacity, 1.0)

    positive_targets = train_target_values[train_target_values > 0]
    peak_threshold = (
        float(np.quantile(positive_targets, 0.80))
        if len(positive_targets) > 0
        else peak_capacity * 0.5
    )

    if radiation_indices:
        train_rad = values[:, radiation_indices[0]][: train_starts[-1] + lookback + horizon]
        max_radiation = float(np.nanmax(train_rad))
        max_radiation = max(max_radiation, 100.0)
    else:
        max_radiation = 900.0

    if bounded_output:
        values = values.copy()
        for idx in target_indices:
            values[:, idx] = values[:, idx] / peak_capacity

    return SplitData(
        train=WindowDataset(values, train_starts, lookback, horizon, target_indices),
        val=WindowDataset(values, val_starts, lookback, horizon, target_indices),
        test=WindowDataset(values, test_starts, lookback, horizon, target_indices),
        columns=columns,
        target_indices=target_indices,
        radiation_indices=radiation_indices,
        peak_capacity=peak_capacity,
        hour_sin_index=hour_sin_index,
        hour_cos_index=hour_cos_index,
        month_sin_index=month_sin_index,
        month_cos_index=month_cos_index,
        peak_threshold=peak_threshold,
        max_radiation=max_radiation,
    )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
