"""Factory module for dynamically building pipeline components."""

from pathlib import Path
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dft_delta_learning.classical_ml.featurizers.column_masking import (
    ColumnMaskingTransformer,
)
from dft_delta_learning.classical_ml.featurizers.molecules import (
    CoulombEigenvalueConfig,
    CoulombEigenvalueFeaturizer,
    MoleculeFeaturizer,
    MoleculeFeaturizerConfig,
    SOAPConfig,
    SOAPFeaturizer,
    SortedCoulombMatrixConfig,
    SortedCoulombMatrixFeaturizer,
)
from dft_delta_learning.classical_ml.featurizers.precomputed import (
    PrecomputedFeatureSelector,
)
from dft_delta_learning.classical_ml.models import (
    KernelRidgeConfig,
    KernelRidgeWithNystromConfig,
    ModelConfig,
    RidgeConfig,
    RidgeWithRBFSamplerConfig,
)
from dft_delta_learning.config import NestedCVCandidateSettings


def build_molecule_featurizer(
    config: MoleculeFeaturizerConfig,
) -> MoleculeFeaturizer:
    """Build the molecule featurizer based on the configuration.

    Args:
        config: Configuration settings for the molecule featurizer.

    Returns:
        Configured molecule featurizer instance.

    """
    if isinstance(config, CoulombEigenvalueConfig):
        return CoulombEigenvalueFeaturizer(n_atoms_max=config.n_atoms_max)
    elif isinstance(config, SortedCoulombMatrixConfig):
        return SortedCoulombMatrixFeaturizer(n_atoms_max=config.n_atoms_max)
    elif isinstance(config, SOAPConfig):
        return SOAPFeaturizer(
            species=config.species,
            r_cut=config.r_cut,
            n_max=config.n_max,
            l_max=config.l_max,
        )
    else:
        raise ValueError(
            f"Unknown molecule featurizer configuration type: {type(config)}"
        )


def build_model(config: ModelConfig) -> BaseEstimator:
    """Build the regression model based on the configuration.

    The returned estimator is wrapped in a
    :class:`~sklearn.compose.TransformedTargetRegressor` with a
    :class:`~sklearn.preprocessing.StandardScaler` so that targets are
    standardised (zero mean, unit variance) before fitting and predictions
    are automatically inverse-transformed back to the original scale.

    Args:
        config: Configuration settings for the regression model.

    Returns:
        :class:`~sklearn.compose.TransformedTargetRegressor` wrapping the
        configured regressor.

    """
    if isinstance(config, RidgeConfig):
        regressor = Ridge(alpha=config.alpha)
    elif isinstance(config, KernelRidgeConfig):
        regressor = KernelRidge(
            alpha=config.alpha, kernel="laplacian", gamma=config.gamma
        )
    elif isinstance(config, RidgeWithRBFSamplerConfig):
        regressor = Pipeline(
            [
                (
                    "rbf_sampler",
                    RBFSampler(
                        gamma=config.gamma,
                        n_components=config.n_components,
                        random_state=42,
                    ),
                ),
                ("ridge", Ridge(alpha=config.alpha)),
            ]
        )
    elif isinstance(config, KernelRidgeWithNystromConfig):
        regressor = Pipeline(
            [
                (
                    "nystrom",
                    Nystroem(
                        kernel="laplacian",
                        gamma=config.gamma,
                        n_components=config.n_components,
                        random_state=42,
                    ),
                ),
                ("ridge", Ridge(alpha=config.alpha)),
            ]
        )
    else:
        raise ValueError(f"Unknown model configuration type: {type(config)}")

    return TransformedTargetRegressor(
        regressor=regressor,
        transformer=StandardScaler(),
    )


def build_pipeline(
    settings: list[NestedCVCandidateSettings],
    use_baseline_as_input: bool = False,
    feature_cache: dict[str, Path] | None = None,
) -> tuple[Pipeline, list[dict[str, Any]]]:
    """Build the complete sklearn pipeline.

    Args:
        settings: List of candidate configurations to search over.
        use_baseline_as_input: Whether to keep the ``baseline`` column as a feature.
        feature_cache: Mapping from a stable featurizer config key to the path
            of pre-computed features on disk. When provided, the pipeline uses
            :class:`PrecomputedFeatureSelector` instead of computing features
            on the fly.

    Returns:
        Tuple of (base pipeline, parameter grid for ``GridSearchCV``).

    """
    columns_to_hide = ["molecule", "target", "delta", "cluster_id"]
    if not use_baseline_as_input:
        columns_to_hide.append("baseline")

    base_pipeline = Pipeline(
        [
            ("featurizer", "passthrough"),
            (
                "column_masking",
                ColumnMaskingTransformer(columns_to_hide=columns_to_hide),
            ),
            ("scaler", StandardScaler()),
            ("model", "passthrough"),
        ],
    )

    if feature_cache is None:
        parameter_grid = [
            {
                "featurizer": [build_molecule_featurizer(s.molecule_featurizer)],
                "model": [build_model(s.model)],
            }
            for s in settings
        ]
    else:
        parameter_grid = [
            {
                "featurizer": [
                    PrecomputedFeatureSelector(
                        feature_cache[s.molecule_featurizer.model_dump_json()]
                    )
                ],
                "model": [build_model(s.model)],
            }
            for s in settings
        ]

    return base_pipeline, parameter_grid
