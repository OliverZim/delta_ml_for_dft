"""Metric definitions and scoring helpers for model evaluation."""

from collections import defaultdict
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import pearsonr, sem
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

MetricValue = int | float | list[float]
MetricStats = dict[str, MetricValue]


def metric_functions() -> dict[str, Any]:
    """Return metric callables used across evaluation.

    Returns:
        Mapping from metric name to callable.

    """
    return {
        "mae": mean_absolute_error,
        "rmse": root_mean_squared_error,
        "r2": r2_score,
        "pearson_r": lambda y_true, y_pred: pearsonr(
            np.ravel(y_true), np.ravel(y_pred)
        )[0],
    }


def scorer(
    estimator: Pipeline, x_eval: pl.DataFrame, y_eval: pl.DataFrame | np.ndarray
) -> MetricStats:
    """Compute standard metrics for a fitted estimator.

    Args:
        estimator: Fitted sklearn pipeline.
        x_eval: Evaluation features.
        y_eval: Ground-truth targets.

    Returns:
        Mapping of metric name to value.

    """
    y_pred = np.asarray(estimator.predict(x_eval), dtype=float)

    return {
        key: metric_function(y_eval, y_pred)
        for key, metric_function in metric_functions().items()
    }


def delta_scorer(
    estimator: Pipeline, x_eval: pl.DataFrame, y_eval: pl.DataFrame | np.ndarray
) -> MetricStats:
    """Compute delta-space and reconstructed target metrics.

    Args:
        estimator: Fitted sklearn pipeline.
        x_eval: Evaluation features, including ``baseline`` and ``target``.
        y_eval: Ground-truth delta values.

    Returns:
        Mapping with ``delta_`` and ``target_`` metric prefixes.

    """
    delta_pred = np.asarray(estimator.predict(x_eval), dtype=float)
    y_reconstructed = x_eval["baseline"].to_numpy() + delta_pred

    delta_metrics = {
        key: metric_function(y_eval, delta_pred)
        for key, metric_function in metric_functions().items()
    }

    target_metrics = {
        key: metric_function(x_eval["target"].to_numpy(), y_reconstructed)
        for key, metric_function in metric_functions().items()
    }

    return {"delta_" + key: value for key, value in delta_metrics.items()} | {
        "target_" + key: value for key, value in target_metrics.items()
    }


def get_metrics_from_cv_results(
    cv_results: dict[str, np.ndarray],
) -> MetricStats:
    """Aggregate cross-validation results into summary statistics.

    Args:
        cv_results: Dictionary returned by ``sklearn.model_selection.cross_validate``.

    Returns:
        Flattened metrics dictionary with means, SEMs, and fold values.

    """
    results = defaultdict()

    # find all keys of the metric functions that are in the cv_results:
    # they are prefixed with "test_"

    for key in cv_results.keys():
        if not key.startswith("test_"):
            continue
        scores = cv_results[key]
        # Mean and Standard Error
        results[f"{key}_mean"] = float(np.mean(scores))
        results[f"{key}_sem"] = float(sem(scores))
        results[key] = scores.tolist()

    return results
