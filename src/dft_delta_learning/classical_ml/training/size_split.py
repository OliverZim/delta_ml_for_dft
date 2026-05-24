"""Size-based generalization experiment for classical ML models.

Train on small molecules (≤N atoms), test on both held-out small molecules
and all large molecules (>N atoms). Measures how well models extrapolate
from small to large molecular systems.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple, Type

import numpy as np
import rich
from pydantic import Field, model_validator
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dft_delta_learning.classical_ml.factory import (
    build_model,
    build_molecule_featurizer,
)
from dft_delta_learning.classical_ml.featurizers.column_masking import (
    ColumnMaskingTransformer,
)
from dft_delta_learning.classical_ml.featurizers.molecules import (
    CoulombEigenvalueConfig,  # noqa: F401
    MoleculeFeaturizerConfig,
    SOAPConfig,  # noqa: F401
    SortedCoulombMatrixConfig,  # noqa: F401
)
from dft_delta_learning.classical_ml.models import (
    KernelRidgeConfig,  # noqa: F401
    KernelRidgeWithNystromConfig,  # noqa: F401
    ModelConfig,
    RidgeConfig,  # noqa: F401
    RidgeWithRBFSamplerConfig,  # noqa: F401
)
from dft_delta_learning.config import DataSettings, JsonFromCliSource
from dft_delta_learning.dataset.data import get_labels, prepare_dataset
from dft_delta_learning.evaluation.metrics import (
    MetricStats,
    delta_scorer,
    metric_functions,
    scorer,
)
from dft_delta_learning.utils import create_experiment_directory


class SizeSplitSettings(BaseSettings):
    """Configuration for size-based generalization experiment."""

    model_config = SettingsConfigDict(cli_parse_args=True, extra="ignore")

    config_file_path: Path | None = Field(
        default=None,
        exclude=True,
        description="Optional JSON config file path.",
    )
    data: DataSettings = Field(
        default_factory=DataSettings,
        description="Shared dataset settings for all candidates.",
    )
    molecule_featurizer: MoleculeFeaturizerConfig = Field(
        default_factory=CoulombEigenvalueConfig,
        description="Configuration for the molecule featurizer.",
    )
    model: ModelConfig = Field(
        default_factory=RidgeConfig,
        description="Configuration for the regression model.",
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to include baseline as a model feature.",
    )
    use_delta_ml: bool = Field(
        default=False,
        description="Whether to predict delta instead of target.",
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
    def check_baseline_as_input_requires_baseline(self) -> "SizeSplitSettings":
        """Ensure baseline_as_input is only used when a baseline is specified."""
        if self.use_baseline_as_input and self.data.baseline is None:
            raise ValueError(
                "use_baseline_as_input is set to True, but no baseline is "
                "specified in the data settings."
            )
        return self

    @model_validator(mode="after")
    def check_delta_ml_requirements(self) -> "SizeSplitSettings":
        """Ensure delta ML is only used when a baseline is specified."""
        if self.use_delta_ml and self.data.baseline is None:
            raise ValueError(
                "Delta ML is enabled, but no baseline is specified in the "
                "data settings."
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


def _build_pipeline(
    molecule_featurizer: MoleculeFeaturizerConfig,
    model: ModelConfig,
    use_baseline_as_input: bool,
) -> Pipeline:
    """Assemble a featurizer + masking + model pipeline.

    Args:
        molecule_featurizer: Featurizer configuration.
        model: Regression model configuration.
        use_baseline_as_input: Whether to keep the ``baseline`` column.

    Returns:
        Scikit-learn pipeline ready for fit/predict.

    """
    featurizer = build_molecule_featurizer(molecule_featurizer)
    regressor = build_model(model)

    columns_to_hide = ["molecule", "target", "delta", "cluster_id"]
    if not use_baseline_as_input:
        columns_to_hide.append("baseline")

    return Pipeline(
        [
            ("featurizer", featurizer),
            (
                "column_masking",
                ColumnMaskingTransformer(columns_to_hide=columns_to_hide),
            ),
            ("scaler", StandardScaler()),
            ("model", regressor),
        ]
    )


def run_size_split(config: SizeSplitSettings) -> dict[str, Any]:
    """Run size-based generalization experiment.

    Args:
        config: Size split configuration including data paths,
            model/featurizer settings, and split parameters.

    Returns:
        Dictionary containing metrics for small train/val/test splits,
        large test split, and baseline predictions.

    """
    # ── 1. Load and prepare dataset ──────────────────────────────────────
    dataset = prepare_dataset(
        molecules=config.data.molecules,
        labels=config.data.labels,
        clusters=config.data.clusters,
        target=config.data.target,
        baseline=config.data.baseline,
    )
    targets = get_labels(dataset, use_delta_ml=config.use_delta_ml)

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
    small_train_idx, small_temp = train_test_split(
        small_idx,
        test_size=0.20,
        random_state=config.random_state,
    )
    small_val_idx, small_test_idx = train_test_split(
        small_temp,
        test_size=0.50,
        random_state=config.random_state,
    )

    print(
        f"Small splits: train={len(small_train_idx)}, "
        f"val={len(small_val_idx)}, test={len(small_test_idx)}"
    )

    # ── 4. Build pipeline and fit on small training set ──────────────────
    pipeline = _build_pipeline(
        config.molecule_featurizer,
        config.model,
        config.use_baseline_as_input,
    )
    scoring_function = delta_scorer if config.use_delta_ml else scorer

    X_train = dataset.iloc[small_train_idx]
    y_train = targets[small_train_idx]

    print("Fitting model on small molecules...")
    pipeline.fit(X_train, y_train)

    # ── 5. Evaluate on all splits ────────────────────────────────────────
    def evaluate(indices: np.ndarray, label: str) -> MetricStats:
        X_eval = dataset.iloc[indices]
        y_eval = targets[indices]
        metrics = scoring_function(pipeline, X_eval, y_eval)
        print(f"  {label}: {metrics}")
        return metrics

    small_train_metrics = evaluate(small_train_idx, "small_train")
    small_val_metrics = evaluate(small_val_idx, "small_val")
    small_test_metrics = evaluate(small_test_idx, "small_test")
    large_test_metrics = evaluate(large_idx, "large_test") if n_large > 0 else {}

    # ── 6. Baseline metrics (how well does raw baseline predict target?) ─
    baseline_metrics: MetricStats = {}
    if config.data.baseline is not None:
        target_vals = dataset["target"].to_numpy()
        baseline_vals = dataset["baseline"].to_numpy()
        baseline_metrics = {
            key: fn(target_vals, baseline_vals)
            for key, fn in metric_functions().items()
        }
        print(f"  baseline (raw): {baseline_metrics}")

    # ── 7. Assemble results ──────────────────────────────────────────────
    return {
        "split_info": {
            "train_max_atoms": config.train_max_atoms,
            "n_total": n_total,
            "n_small": n_small,
            "n_large": n_large,
            "n_small_train": int(len(small_train_idx)),
            "n_small_val": int(len(small_val_idx)),
            "n_small_test": int(len(small_test_idx)),
            "n_large_test": int(len(large_idx)),
            "small_atom_range": [
                int(atom_counts[small_idx].min()),
                int(atom_counts[small_idx].max()),
            ],
            "large_atom_range": (
                [int(atom_counts[large_idx].min()), int(atom_counts[large_idx].max())]
                if n_large > 0
                else None
            ),
        },
        "small_train_metrics": small_train_metrics,
        "small_val_metrics": small_val_metrics,
        "small_test_metrics": small_test_metrics,
        "large_test_metrics": large_test_metrics,
        "baseline_metrics": baseline_metrics,
        "config": json.loads(config.model_dump_json()),
    }


if __name__ == "__main__":
    config = SizeSplitSettings()
    print(
        "Executing size-based generalization experiment "
        "with the following configuration:"
    )
    rich.print(config)

    experiment_dir = create_experiment_directory(
        config.experiment_dir,
        add_time_dir=True,
    )
    config.save(experiment_dir / "config.json")

    results = run_size_split(config)

    with open(experiment_dir / "results.json", "w") as f:
        json.dump(results, f, indent=4)

    print(f"Size split experiment finished. Results saved to: {experiment_dir}")
