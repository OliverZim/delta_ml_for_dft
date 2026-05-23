"""Transformer for dropping columns during model fitting."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ColumnMaskingTransformer(BaseEstimator, TransformerMixin):
    """Drop selected columns from a pandas DataFrame.

    Args:
        columns_to_hide: Column names to remove during transform.

    """

    def __init__(self, columns_to_hide: list[str]):
        """Initialize the transformer.

        Args:
            columns_to_hide: Column names to remove during transform.

        """
        self.columns_to_hide = columns_to_hide

    def fit(
        self, X: pd.DataFrame, y: pd.DataFrame | None = None
    ) -> "ColumnMaskingTransformer":
        """No-op fit for sklearn API compatibility.

        Args:
            X: Input DataFrame.
            y: Ignored.

        Returns:
            The fitted transformer.

        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop the configured columns from the input DataFrame.

        Args:
            X: Input DataFrame.

        Returns:
            DataFrame without the masked columns.

        """
        return X.drop(columns=self.columns_to_hide, errors="ignore")
