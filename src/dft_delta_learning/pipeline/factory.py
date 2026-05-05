"""Factory module for dynamically building pipeline components."""

from sklearn.base import BaseEstimator
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from dft_delta_learning.config import TrainSettings
from dft_delta_learning.featurizers.column_masking import ColumnMaskingTransformer
from dft_delta_learning.featurizers.molecules import (
    CoulombEigenvalueConfig,
    CoulombEigenvalueFeaturizer,
    MoleculeFeaturizer,
    MoleculeFeaturizerConfig,
    SortedCoulombMatrixConfig,
    SortedCoulombMatrixFeaturizer,
)
from dft_delta_learning.pipeline.models import (
    KernelRidgeConfig,
    KernelRidgeWithNystromConfig,
    ModelConfig,
    RidgeConfig,
    RidgeWithRBFSamplerConfig,
)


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
    else:
        raise ValueError(
            f"Unknown molecule featurizer configuration type: {type(config)}"
        )


def build_model(config: ModelConfig) -> BaseEstimator:
    """Build the regression model based on the configuration.

    Args:
        config: Configuration settings for the regression model.

    Returns:
        Configured scikit-learn regressor instance.
    """
    if isinstance(config, RidgeConfig):
        return Ridge(alpha=config.alpha)
    elif isinstance(config, KernelRidgeConfig):
        return KernelRidge(alpha=config.alpha, kernel="laplacian", gamma=config.gamma)
    elif isinstance(config, RidgeWithRBFSamplerConfig):
        return Pipeline(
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
        return Pipeline(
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


def build_pipeline(train_settings: TrainSettings) -> Pipeline:
    """Build the complete sklearn pipeline.

    Args:
        train_settings: Training configuration that controls column masking and model.

    Returns:
        Configured sklearn pipeline.
    """
    columns_to_hide = ["index", "target"]
    if train_settings.data.baseline is not None:
        if not train_settings.use_baseline_as_input:
            columns_to_hide.append("baseline")
        columns_to_hide.append("delta")

    return Pipeline(
        [
            (
                "column_masking",
                ColumnMaskingTransformer(columns_to_hide=columns_to_hide),
            ),
            ("model", build_model(train_settings.model)),
        ]
    )
