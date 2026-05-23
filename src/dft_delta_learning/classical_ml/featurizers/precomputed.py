"""Transformer for loading pre-computed molecular features from disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class PrecomputedFeatureSelector(BaseEstimator, TransformerMixin):
    """Load pre-computed features from disk, selecting rows that match the input index.

    This transformer is designed to replace an on-the-fly featurizer in an
    sklearn ``Pipeline`` when the features are computed once on the full dataset
    and cached to disk. It assumes the cached DataFrame shares the same row
    ordering / index as the data passed to ``transform``.

    Args:
        cache_path: Path to the parquet file containing the pre-computed
            features for the *entire* dataset.

    """

    def __init__(self, cache_path: str | Path) -> None:
        """Initialize the selector.

        Args:
            cache_path: Path to the parquet file containing the pre-computed
                features for the *entire* dataset.

        """
        self.cache_path = cache_path

    def fit(self, X: Any, y: Any | None = None) -> "PrecomputedFeatureSelector":
        """No-op fit for sklearn API compatibility.

        Args:
            X: Ignored.
            y: Ignored.

        Returns:
            The fitted selector.

        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Load pre-computed features and select rows matching the input index.

        Args:
            X: DataFrame whose index identifies the rows to select.

        Returns:
            DataFrame of pre-computed features for the requested rows.

        """
        full_features = pd.read_parquet(Path(self.cache_path))
        return full_features.loc[X.index]
