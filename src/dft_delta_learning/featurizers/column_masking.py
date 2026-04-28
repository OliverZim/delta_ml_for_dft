"""Transformer for dropping columns during model fitting."""

import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin


class ColumnMaskingTransformer(BaseEstimator, TransformerMixin):
    """Drop selected columns from a Polars DataFrame.

    Args:
        columns_to_hide: Column names to remove during transform.
    """

    def __init__(self, columns_to_hide: list[str]):
        self.columns_to_hide = columns_to_hide

    def fit(
        self, X: pl.DataFrame, y: pl.DataFrame | None = None
    ) -> "ColumnMaskingTransformer":
        """No-op fit to comply with the sklearn transformer API.

        Args:
            X: Input features.
            y: Optional target values.

        Returns:
            Self.
        """
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """Drop configured columns from the input data.

        Args:
            X: Input features.

        Returns:
            DataFrame without hidden columns.
        """
        return X.drop(self.columns_to_hide)
