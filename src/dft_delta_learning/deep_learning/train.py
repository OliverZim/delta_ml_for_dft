"""Deep Learning single-run training entry point.

Cluster-aware splitting, model dispatch (SchNet / GCN / GINE), and JSON
output.  Designed for one-shot training — no nested CV and no multi-model
loops.
"""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from dft_delta_learning.config import DLSettings
from dft_delta_learning.dataset.data import get_labels, prepare_dataset
from dft_delta_learning.deep_learning.dataloader import (
    build_graph_dataset,
    build_schnet_dataset,
)
from dft_delta_learning.deep_learning.model_impl import (
    compute_metrics,
    normalize_target,
    predict_gcn,
    predict_gine,
    predict_schnet,
    train_gcn,
    train_gine,
    train_schnet,
)
from dft_delta_learning.splitting.splitting import cluster_aware_split
from dft_delta_learning.utils import create_experiment_directory, get_device


def _build_dataloaders(
    data: list,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader | None:
    """Build a ``DataLoader`` for the given subset of data objects.

    Args:
        data: Full list of PyG ``Data`` objects.
        indices: Integer indices selecting the desired subset.
        batch_size: Number of graphs per batch.
        shuffle: Whether to shuffle each epoch.

    Returns:
        A ``DataLoader``, or ``None`` if ``indices`` is empty.
    """
    if len(indices) == 0:
        return None
    subset = [data[i] for i in indices]
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=4)


def _predict_on_loader(
    predict_fn: Callable[..., np.ndarray],
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Run inference on a loader, returning flat predictions."""
    return predict_fn(model, loader, device)


def run_training(config: DLSettings) -> dict[str, Any]:
    """Execute a single deep-learning training run.

    Args:
        config: Full experiment configuration.

    Returns:
        Dictionary with ``test_metrics``, ``holdout_metrics``, and the
        serialised config.

    """
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    dataset = prepare_dataset(
        molecules=config.data.molecules,
        labels=config.data.labels,
        clusters=config.data.clusters,
        target=config.data.target,
        baseline=config.data.baseline,
    )
    targets = get_labels(dataset, use_delta_ml=config.use_delta_ml)
    baseline_array = (
        dataset["baseline"].to_numpy() if config.data.baseline is not None else None
    )

    # ------------------------------------------------------------------
    # 2. Cluster-aware split
    # ------------------------------------------------------------------
    holdout_idx, train_idx, val_idx, test_idx = cluster_aware_split(
        dataset,
        holdout_cluster_min_size=1000,
        test_size=0.10,
        val_size=0.10,
        random_state=42,
    )

    # ------------------------------------------------------------------
    # 3. Normalize targets using *only* training statistics
    # ------------------------------------------------------------------
    targets_norm, target_mean, target_std = normalize_target(targets, train_idx)

    # ------------------------------------------------------------------
    # 4. Build model-specific dataset & dispatch
    # ------------------------------------------------------------------
    model_name = config.model.name
    import os

    env_device = os.environ.get("DFT_DL_DEVICE")
    device_str = get_device(env_device)
    device = torch.device(device_str)
    if device_str != config.training.device:
        print(
            f"Using device '{device_str}' "
            f"(override: env={env_device}, config={config.training.device})"
        )

    baseline_col = "baseline" if config.use_baseline_as_input else None

    if model_name in ("gcn", "gine"):
        data_list = build_graph_dataset(
            dataset,
            list(range(len(dataset))),
            targets_norm,
            baseline_array,
            baseline_col=baseline_col,
        )
    elif model_name == "schnet":
        data_list = build_schnet_dataset(
            dataset,
            list(range(len(dataset))),
            targets_norm,
            baseline_array,
            baseline_col=baseline_col,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name!r}")

    # Build DataLoaders -------------------------------------------------------
    batch_size = config.training.batch_size
    train_loader = _build_dataloaders(data_list, train_idx, batch_size, shuffle=True)
    val_loader = _build_dataloaders(data_list, val_idx, batch_size, shuffle=False)
    test_loader = _build_dataloaders(data_list, test_idx, batch_size, shuffle=False)
    holdout_loader = _build_dataloaders(
        data_list, holdout_idx, batch_size, shuffle=False
    )

    # Train and validation loaders must exist for any meaningful split
    assert train_loader is not None, "Training set must not be empty"
    assert val_loader is not None, "Validation set must not be empty"

    # Merge model config with training hyperparams for the train functions
    combined_cfg: Any = SimpleNamespace(
        **config.model.model_dump(),
        **config.training.model_dump(),
    )

    # Train -------------------------------------------------------------------
    if model_name == "schnet":
        model, best_metrics, history = train_schnet(
            combined_cfg, train_loader, val_loader, device
        )
        predict_fn = predict_schnet
    elif model_name == "gcn":
        model, best_metrics, history = train_gcn(
            combined_cfg, train_loader, val_loader, device
        )
        predict_fn = predict_gcn
    elif model_name == "gine":
        model, best_metrics, history = train_gine(
            combined_cfg, train_loader, val_loader, device
        )
        predict_fn = predict_gine
    else:
        raise ValueError(f"Unknown model name: {model_name!r}")

    # ------------------------------------------------------------------
    # 5. Evaluate on test set
    # ------------------------------------------------------------------
    test_metrics: dict[str, float] = {}
    if test_loader is not None:
        test_preds_norm = _predict_on_loader(predict_fn, model, test_loader, device)
        test_preds = test_preds_norm * target_std + target_mean  # denormalise
        test_true = targets[test_idx]

        if config.use_delta_ml and baseline_array is not None:
            test_baselines = baseline_array[test_idx]
            _add_delta_metrics(test_metrics, test_true, test_preds, test_baselines)
        else:
            test_metrics.update(compute_metrics(test_true, test_preds))

    # ------------------------------------------------------------------
    # 6. Evaluate on holdout set
    # ------------------------------------------------------------------
    holdout_metrics: dict[str, float] = {}
    if holdout_loader is not None:
        holdout_preds_norm = _predict_on_loader(
            predict_fn, model, holdout_loader, device
        )
        holdout_preds = holdout_preds_norm * target_std + target_mean
        holdout_true = targets[holdout_idx]

        if config.use_delta_ml and baseline_array is not None:
            holdout_baselines = baseline_array[holdout_idx]
            _add_delta_metrics(
                holdout_metrics,
                holdout_true,
                holdout_preds,
                holdout_baselines,
            )
        else:
            holdout_metrics.update(compute_metrics(holdout_true, holdout_preds))

    return {
        "test_metrics": test_metrics,
        "holdout_metrics": holdout_metrics,
        "best_val_metrics": best_metrics,
        "history": history,
        "model": model,
        "config": config,
    }


def _add_delta_metrics(
    metrics: dict[str, float],
    true_delta: np.ndarray,
    pred_delta: np.ndarray,
    baselines: np.ndarray,
) -> None:
    """Compute delta-space and reconstructed-target metrics, adding them
    in-place to ``metrics`` with ``delta_`` and ``target_`` prefixes."""
    delta_m = compute_metrics(true_delta, pred_delta)
    for k, v in delta_m.items():
        metrics[f"delta_{k}"] = v

    true_target = true_delta + baselines
    pred_target = pred_delta + baselines
    target_m = compute_metrics(true_target, pred_target)
    for k, v in target_m.items():
        metrics[f"target_{k}"] = v


# =============================================================================
# __main__  (entry point)
# =============================================================================


if __name__ == "__main__":
    # Load configuration from JSON (CLI → JSON file → env priority).
    # Pyright cannot statically verify that the JSON source provides the
    # required ``model`` field — at runtime the JSON file fills it in.
    config = DLSettings()  # type: ignore
    print(f"Training {config.model.name} on {config.data.target}")

    # Experiment directory
    experiment_dir = create_experiment_directory(
        config.experiment_dir, add_time_dir=True
    )
    config.save(experiment_dir / "config.json")
    print(f"Experiment directory: {experiment_dir}")

    # Run training
    results = run_training(config)

    # Save outputs ------------------------------------------------------------
    _ = results.pop("best_val_metrics")
    model = results.pop("model")
    history = results.pop("history")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.model_dump(mode="json"),
        },
        experiment_dir / "checkpoint.pt",
    )

    # Results JSON (exclude non-serialisable objects — only metrics + config)
    results_out = {
        k: v
        for k, v in results.items()
        if k in ("test_metrics", "holdout_metrics", "config")
    }
    results_out["config"] = config.model_dump(mode="json")
    with open(experiment_dir / "results.json", "w") as f:
        json.dump(results_out, f, indent=4, default=str)

    # History CSV
    if history:
        with open(experiment_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    print(f"Training complete. Results saved to {experiment_dir}")
