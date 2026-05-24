"""Utility helpers for experiments and metric persistence."""

import json
from datetime import datetime
from pathlib import Path

from dft_delta_learning.evaluation.metrics import MetricStats


def get_available_cores() -> int:
    """Return the number of CPU cores available for parallel work.

    Currently hard-coded to 1 to avoid memory exhaustion from nested
    parallelism (e.g., ``cross_validate`` × ``GridSearchCV`` × DScribe
    all spawning workers simultaneously on 130k-molecule datasets).

    Returns:
        Always 1.
    """
    return 1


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


def get_device(override: str | None = None) -> str:
    """Determine the best available torch device.

    Priority: env-var override > CUDA > MPS > CPU.

    Args:
        override: Optional device string from DFT_DL_DEVICE env var.

    Returns:
        Device string: ``"cuda"``, ``"mps"``, ``"cpu"``, or the
        override value directly.
    """
    import torch

    if override:
        return override
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
