"""Size-based generalization experiment for deep learning models.

Train on small molecules (≤N atoms), evaluate on both held-out small molecules
and all large molecules (>N atoms). Measures how well deep-learning models
extrapolate from small to large molecular systems.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Tuple, Type

import numpy as np
import torch
from pydantic import Field, model_validator
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from dft_delta_learning.config import DataSettings, DLTrainSettings, JsonFromCliSource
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
from dft_delta_learning.deep_learning.models import DLModelConfig
from dft_delta_learning.utils import create_experiment_directory

# =============================================================================
# Configuration
# =============================================================================


class DLSizeSplitSettings(BaseSettings):
    """Configuration for size-based generalization experiment with DL models."""

    model_config = SettingsConfigDict(cli_parse_args=True, extra="ignore")

    config_file_path: Path | None = Field(
        default=None,
        exclude=True,
        description="Optional JSON config file path.",
    )
    data: DataSettings = Field(
        default_factory=DataSettings,
        description="Dataset settings.",
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to include baseline as a model feature.",
    )
    use_delta_ml: bool = Field(
        default=False,
        description="Whether to predict delta instead of target.",
    )
    model: DLModelConfig = Field(
        description="Configuration for the deep learning model.",
    )
    training: DLTrainSettings = Field(
        default_factory=DLTrainSettings,
        description="Training hyperparameters.",
    )
    train_max_atoms: int = Field(
        default=10,
        description="Molecules with ≤N atoms go to the train/val/test split.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed for train/val/test splitting.",
    )
    experiment_dir: Path = Field(
        default=Path("experiments"),
        description="Base directory for saving experiment outputs.",
    )

    @model_validator(mode="after")
    def check_delta_ml_requirements(self) -> "DLSizeSplitSettings":
        """Ensure delta ML is only used when a baseline is specified."""
        if self.use_delta_ml and self.data.baseline is None:
            raise ValueError(
                "Delta ML is enabled, but no baseline is specified in the "
                "data settings."
            )
        return self

    @model_validator(mode="after")
    def check_baseline_as_input_requires_baseline(
        self,
    ) -> "DLSizeSplitSettings":
        """Ensure baseline_as_input is only used when a baseline is specified."""
        if self.use_baseline_as_input and self.data.baseline is None:
            raise ValueError(
                "use_baseline_as_input is set to True, but no baseline is "
                "specified in the data settings."
            )
        return self

    def save(self, path: Path) -> None:
        """Persist the current configuration as JSON.

        Args:
            path: Destination file path.

        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=4))

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Define the priority order of configuration sources.

        Order: init → CLI args → JSON file → environment variables.

        Returns:
            Tuple of settings sources in resolution order.

        """
        return (
            init_settings,
            CliSettingsSource(settings_cls, cli_parse_args=True),
            JsonFromCliSource(settings_cls),
            env_settings,
        )


# =============================================================================
# Helpers
# =============================================================================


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


def _add_delta_metrics(
    metrics: dict[str, float],
    true_delta: np.ndarray,
    pred_delta: np.ndarray,
    baselines: np.ndarray,
) -> None:
    """Compute delta-space and reconstructed-target metrics.

    Adds metrics in-place to ``metrics`` with ``delta_`` and ``target_``
    prefixes.
    """
    delta_m = compute_metrics(true_delta, pred_delta)
    for k, v in delta_m.items():
        metrics[f"delta_{k}"] = v

    true_target = true_delta + baselines
    pred_target = pred_delta + baselines
    target_m = compute_metrics(true_target, pred_target)
    for k, v in target_m.items():
        metrics[f"target_{k}"] = v


# =============================================================================
# Main experiment function
# =============================================================================


def run_size_split(config: DLSizeSplitSettings) -> dict[str, Any]:
    """Run size-based generalization experiment.

    Args:
        config: Size split configuration including data paths,
            model settings, and split parameters.

    Returns:
        Dictionary containing small_test / large_test metrics,
        split info, and model state.

    """
    # ── 1. Load data ─────────────────────────────────────────────────────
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

    # ── 2. Compute atom counts and split by size ─────────────────────────
    atom_counts = np.array([len(atoms) for atoms in dataset["molecule"]])
    small_idx = np.flatnonzero(atom_counts <= config.train_max_atoms)
    large_idx = np.flatnonzero(atom_counts > config.train_max_atoms)

    n_total = len(dataset)
    n_small = len(small_idx)
    n_large = len(large_idx)

    print(
        f"Dataset: {n_total} molecules "
        f"(≤{config.train_max_atoms} atoms: {n_small}, "
        f">{config.train_max_atoms} atoms: {n_large})"
    )
    print(
        f"  Small atom range: {atom_counts[small_idx].min()}–"
        f"{atom_counts[small_idx].max()}"
    )
    if n_large > 0:
        print(
            f"  Large atom range: {atom_counts[large_idx].min()}–"
            f"{atom_counts[large_idx].max()}"
        )

    # ── 3. Split small molecules: train / val / test (80 / 10 / 10) ──────
    small_train, small_temp = train_test_split(
        small_idx,
        test_size=0.20,
        random_state=config.random_state,
    )
    small_val, small_test = train_test_split(
        small_temp,
        test_size=0.50,
        random_state=config.random_state,
    )
    # All large molecules go to test
    large_test = large_idx

    print(
        f"Splits: small_train={len(small_train)}, "
        f"small_val={len(small_val)}, small_test={len(small_test)}, "
        f"large_test={len(large_test)}"
    )

    # ── 4. Normalize targets using *only* small training statistics ───────
    targets_norm, target_mean, target_std = normalize_target(targets, small_train)

    # ── 5. Build model-specific dataset for ALL molecules ─────────────────
    model_name = config.model.name
    device = torch.device(config.training.device)
    all_indices = list(range(len(dataset)))

    if model_name in ("gcn", "gine"):
        data_list = build_graph_dataset(
            dataset, all_indices, targets_norm, baseline_array
        )
    elif model_name == "schnet":
        data_list = build_schnet_dataset(
            dataset, all_indices, targets_norm, baseline_array
        )
    else:
        raise ValueError(f"Unknown model name: {model_name!r}")

    # ── 6. Build DataLoaders ─────────────────────────────────────────────
    batch_size = config.training.batch_size
    train_loader = _build_dataloaders(data_list, small_train, batch_size, shuffle=True)
    val_loader = _build_dataloaders(data_list, small_val, batch_size, shuffle=False)
    small_test_loader = _build_dataloaders(
        data_list, small_test, batch_size, shuffle=False
    )
    large_test_loader = _build_dataloaders(
        data_list, large_test, batch_size, shuffle=False
    )

    assert train_loader is not None, "Training set must not be empty"
    assert val_loader is not None, "Validation set must not be empty"

    # ── 7. Train model ───────────────────────────────────────────────────
    combined_cfg: Any = SimpleNamespace(
        **config.model.model_dump(),
        **config.training.model_dump(),
    )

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

    # ── 8. Evaluate on small test set (in-domain) ────────────────────────
    small_test_metrics: dict[str, float] = {}
    if small_test_loader is not None:
        preds_norm = _predict_on_loader(predict_fn, model, small_test_loader, device)
        preds = preds_norm * target_std + target_mean
        true_vals = targets[small_test]

        if config.use_delta_ml and baseline_array is not None:
            baselines = baseline_array[small_test]
            _add_delta_metrics(small_test_metrics, true_vals, preds, baselines)
        else:
            small_test_metrics.update(compute_metrics(true_vals, preds))

    # ── 9. Evaluate on large test set (out-of-domain) ─────────────────────
    large_test_metrics: dict[str, float] = {}
    if large_test_loader is not None:
        preds_norm = _predict_on_loader(predict_fn, model, large_test_loader, device)
        preds = preds_norm * target_std + target_mean
        true_vals = targets[large_test]

        if config.use_delta_ml and baseline_array is not None:
            baselines = baseline_array[large_test]
            _add_delta_metrics(large_test_metrics, true_vals, preds, baselines)
        else:
            large_test_metrics.update(compute_metrics(true_vals, preds))

    # ── 10. Baseline metrics (raw baseline vs target) ─────────────────────
    baseline_metrics: dict[str, float] = {}
    if config.data.baseline is not None and baseline_array is not None:
        target_vals = dataset["target"].to_numpy()
        baseline_metrics = compute_metrics(target_vals, baseline_array)

    # ── 11. Assemble results ──────────────────────────────────────────────
    return {
        "small_test_metrics": small_test_metrics,
        "large_test_metrics": large_test_metrics,
        "baseline_metrics": baseline_metrics,
        "best_val_metrics": best_metrics,
        "split_info": {
            "train_max_atoms": config.train_max_atoms,
            "n_total": n_total,
            "n_small": n_small,
            "n_large": n_large,
            "train_size": int(len(small_train)),
            "val_size": int(len(small_val)),
            "small_test_size": int(len(small_test)),
            "large_test_size": int(len(large_test)),
            "small_atom_range": [
                int(atom_counts[small_idx].min()),
                int(atom_counts[small_idx].max()),
            ],
            "large_atom_range": (
                [
                    int(atom_counts[large_idx].min()),
                    int(atom_counts[large_idx].max()),
                ]
                if n_large > 0
                else None
            ),
        },
        "model": model,
        "history": history,
        "config": config,
    }


# =============================================================================
# __main__  (entry point)
# =============================================================================


if __name__ == "__main__":
    # Load configuration from JSON (CLI → JSON file → env priority).
    # Pyright cannot statically verify that the JSON source provides the
    # required ``model`` field — at runtime the JSON file fills it in.
    config = DLSizeSplitSettings()  # type: ignore
    print(
        "Executing size-based generalization experiment "
        "with the following configuration:"
    )
    print(f"  Model: {config.model.name}")
    print(f"  Target: {config.data.target}")
    if config.use_delta_ml:
        print(f"  Delta ML with baseline: {config.data.baseline}")
    print(f"  Train max atoms: {config.train_max_atoms}")

    # Experiment directory
    experiment_dir = create_experiment_directory(
        config.experiment_dir, add_time_dir=True
    )
    config.save(experiment_dir / "config.json")
    print(f"Experiment directory: {experiment_dir}")

    # Run experiment
    results = run_size_split(config)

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

    # Results JSON (only serialisable fields)
    results_out = {
        k: v
        for k, v in results.items()
        if k
        in (
            "small_test_metrics",
            "large_test_metrics",
            "baseline_metrics",
            "split_info",
            "config",
        )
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

    print(f"Size split experiment finished. Results saved to {experiment_dir}")
