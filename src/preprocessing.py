"""Chronological train / validation / test split.

Seasons, oldest to newest:
    2014-15            warmup      only provides history for rolling features; never trained on,
                                   because every team starts it with an empty history
    2015-16 - 2023-24  train       model fitting
    2024-25            validation  model selection and tuning
    2025-26            test        final evaluation, used once at the very end
    2026-27            live        season in progress: recent history for predictions only,
                                   never used for training or evaluation
"""

from __future__ import annotations

import pandas as pd

from src.data_loader import CURRENT_SEASON

WARMUP_SEASONS = ["1415"]
TRAIN_SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324"]
VALIDATION_SEASONS = ["2425"]
TEST_SEASONS = ["2526"]
LIVE_SEASONS = [CURRENT_SEASON]

SPLIT_ORDER = ["warmup", "train", "validation", "test", "live"]
_SEASON_TO_SPLIT = {
    **{s: "warmup" for s in WARMUP_SEASONS},
    **{s: "train" for s in TRAIN_SEASONS},
    **{s: "validation" for s in VALIDATION_SEASONS},
    **{s: "test" for s in TEST_SEASONS},
    **{s: "live" for s in LIVE_SEASONS},
}


def assign_split(seasons: pd.Series) -> pd.Series:
    """Map season codes to split names. Unknown seasons raise instead of being silently dropped."""
    split = seasons.map(_SEASON_TO_SPLIT)
    unknown = sorted(seasons[split.isna()].unique())
    if unknown:
        raise ValueError(f"Seasons not assigned to any split: {unknown}")
    return split


def get_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name not in SPLIT_ORDER:
        raise ValueError(f"Unknown split {name!r}; choose from {SPLIT_ORDER}")
    return df[df["split"] == name].reset_index(drop=True)
