"""Utility helpers for experiments and metric persistence."""

import json
from datetime import datetime
from pathlib import Path

from dft_delta_learning.evaluation.metrics import MetricStats


def create_experiment_directory(path: Path, add_time_dir: bool = True) -> Path:
    """Create an experiment output directory.

    Args:
        path: Base directory for experiments.
        add_time_dir: Whether to add a timestamped subdirectory.

    Returns:
        Path to the created experiment directory.

    """
    if add_time_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_path = path / timestamp
    else:
        experiment_path = path

    experiment_path.mkdir(parents=True, exist_ok=True)
    return experiment_path


def save_metrics(metrics: MetricStats, path: Path) -> None:
    """Write metrics to a JSON file.

    Args:
        metrics: Metrics dictionary to serialize.
        path: Destination JSON path.

    """
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)
