"""Training entry point for baseline and delta learning pipelines."""

import polars as pl
import rich
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from dft_delta_learning.config import ExperimentSettings, TrainSettings
from dft_delta_learning.dataset.data import get_labels, prepare_dataset
from dft_delta_learning.evaluation.metrics import (
    MetricStats,
    delta_scorer,
    get_metrics_from_cv_results,
    scorer,
)
from dft_delta_learning.featurizers.column_masking import ColumnMaskingTransformer
from dft_delta_learning.featurizers.molecules import CoulombEigenvalueFeaturizer
from dft_delta_learning.utils import create_experiment_directory, save_metrics


# TODO: Make the pipeline configurable (i.e. choice of models and additional
# transformers)
def build_pipeline(train_settings: TrainSettings) -> Pipeline:
    """Build the sklearn pipeline with column masking and a Ridge regressor.

    Args:
        train_settings: Training configuration that controls column masking.

    Returns:
        Configured sklearn pipeline.
    """

    columns_to_hide = ["index", "target"]
    if not train_settings.use_baseline_as_input:
        columns_to_hide.append("baseline")
    if train_settings.use_delta_ml:
        columns_to_hide.append("delta")

    return Pipeline(
        [
            (
                "column_masking",
                ColumnMaskingTransformer(columns_to_hide=columns_to_hide),
            ),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def train(train_settings: TrainSettings) -> MetricStats:
    """Train the model, run cross-validation, and evaluate on a holdout set.

    Args:
        train_settings: Training configuration.

    Returns:
        Aggregated cross-validation metrics with holdout metrics prefixed by
        ``holdout_``.
    """
    dataset = prepare_dataset(
        molecules=train_settings.data.molecules,
        molecule_featurizer=CoulombEigenvalueFeaturizer(
            n_atoms_max=29
        ),  # TODO: The molecule featurizer should be configurable
        labels=train_settings.data.labels,
        target=train_settings.data.target,
        baseline=train_settings.data.baseline,
    )

    # TODO: At some point we want to have different types of splits to choose from
    train_indices, test_indices = train_test_split(
        dataset["index"].to_list(),
        test_size=train_settings.test_size,
        random_state=train_settings.random_state,
        shuffle=True,
    )

    data_train = dataset.filter(pl.col("index").is_in(train_indices))
    targets_train = get_labels(data_train, use_delta_ml=train_settings.use_delta_ml)

    data_test = dataset.filter(pl.col("index").is_in(test_indices))
    targets_test = get_labels(data_test, use_delta_ml=train_settings.use_delta_ml)

    scroring_function = delta_scorer if train_settings.use_delta_ml else scorer

    cv = KFold(
        n_splits=train_settings.n_folds,
        shuffle=True,
        random_state=train_settings.random_state,
    )

    cv_results = cross_validate(
        build_pipeline(train_settings=train_settings),
        data_train,
        targets_train,
        cv=cv,
        scoring=scroring_function,
        n_jobs=1,
        return_train_score=False,
    )

    metrics = get_metrics_from_cv_results(cv_results)

    pipeline = build_pipeline(train_settings)
    pipeline.fit(data_train, targets_train)
    test_metrics = scroring_function(pipeline, data_test, targets_test)
    holdout_metrics = {"holdout_" + key: value for key, value in test_metrics.items()}

    return metrics | holdout_metrics


if __name__ == "__main__":
    config = ExperimentSettings()
    print("Executing training with the following configuration:")
    rich.print(config)

    experiment_dir = create_experiment_directory(
        config.experiment_dir,
        add_time_dir=True,
    )
    config.save(experiment_dir / "config.json")

    metrics = train(config.training_settings)
    rich.print(metrics)
    save_metrics(metrics, experiment_dir / "results.json")
    print("Experiment finished.")
