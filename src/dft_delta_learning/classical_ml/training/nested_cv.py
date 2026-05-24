"""Nested cross-validation with GroupKFold and cluster-based splits."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from shutil import rmtree
from typing import Any, cast

import numpy as np
import pandas as pd
import rich
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate

from dft_delta_learning.classical_ml.factory import (
    build_molecule_featurizer,
    build_pipeline,
)
from dft_delta_learning.config import NestedCVSettings
from dft_delta_learning.dataset.data import get_labels, prepare_dataset
from dft_delta_learning.evaluation.metrics import delta_scorer, scorer
from dft_delta_learning.utils import (
    create_experiment_directory,
    get_available_cores,
    save_metrics,
)


def _compute_feature_cache(
    dataset: pd.DataFrame,
    candidates: list,
    cache_dir: Path,
) -> dict[str, Path]:
    """Pre-compute molecular features for each unique featurizer config.

    Because molecular descriptors are pure functions of the molecule itself,
    computing them on the full dataset upfront avoids redundant work across
    CV splits.

    Args:
        dataset: Full dataset (including holdout rows).
        candidates: List of candidate settings.
        cache_dir: Temporary directory to store parquet files.

    Returns:
        Mapping from a stable featurizer config key to the parquet path.

    """
    feature_cache: dict[str, Path] = {}
    for candidate in candidates:
        config_key = candidate.molecule_featurizer.model_dump_json()
        if config_key not in feature_cache:
            featurizer = build_molecule_featurizer(candidate.molecule_featurizer)
            features = featurizer.fit_transform(dataset)
            cache_path = cache_dir / f"features_{hash(config_key)}.parquet"
            features.to_parquet(cache_path)
            feature_cache[config_key] = cache_path

    return feature_cache


def run_nested_cv(config: NestedCVSettings) -> dict:
    """Run nested cross-validation for model selection and evaluation.

    The outer loop evaluates generalization across structurally distinct
    molecular clusters (GroupKFold by cluster_id). The inner loop selects
    the best featurizer/model candidate via GridSearchCV. Small clusters
    are held out for a final unseen-scaffold evaluation.

    When only one candidate is provided (``len(config.train_candidates)
    == 1``), the inner CV (GridSearchCV) is skipped entirely and the
    pipeline is evaluated directly via ``cross_validate``, saving
    ``inner_folds × outer_folds`` wasted fits. The returned dictionary
    shape is identical regardless of the path taken.

    Args:
        config: Full nested CV configuration including data paths,
            candidate models, and split parameters.

    Returns:
        Dictionary with outer fold metadata, mean score, final model
        selection, and holdout metrics.

    """
    # 1. Prepare data & isolate holdout set
    dataset = prepare_dataset(
        molecules=config.data.molecules,
        labels=config.data.labels,
        clusters=config.data.clusters,
        target=config.data.target,
        baseline=config.data.baseline,
    )

    targets = get_labels(dataset, use_delta_ml=config.use_delta_ml)
    groups = dataset["cluster_id"].to_numpy()

    # Isolate small clusters as a holdout set to test generalization on
    # rare scaffolds that are under-represented in the training distribution.
    cluster_counts = dataset["cluster_id"].value_counts()
    small_clusters = cluster_counts[
        cluster_counts < config.holdout_cluster_min_size
    ].index.tolist()
    holdout_mask = dataset["cluster_id"].isin(small_clusters).to_numpy()

    X_train = dataset.iloc[~holdout_mask]
    y_train = targets[~holdout_mask]
    groups_train = groups[~holdout_mask]

    cache_dir = Path(tempfile.mkdtemp(prefix="nested_cv_features_"))
    scoring_function = delta_scorer if config.use_delta_ml else scorer

    # 2. Pre-compute features on the full dataset once per unique featurizer
    feature_cache = _compute_feature_cache(dataset, config.train_candidates, cache_dir)

    base_pipeline, parameter_grid = build_pipeline(
        settings=config.train_candidates,
        use_baseline_as_input=config.use_baseline_as_input,
        feature_cache=feature_cache,
    )

    # Clean scikit-learn interface for your custom scoring rules
    # When delta ML is enabled, metrics are prefixed with "target_" and "delta_".
    # For model selection we care about the reconstructed target error.
    selection_metric = (
        f"target_{config.selection_metric}"
        if config.use_delta_ml
        else config.selection_metric
    )

    def sklearn_scorer(estimator: Any, X: Any, y: Any) -> float:
        metrics = cast(dict[str, float], scoring_function(estimator, X, y))
        return -metrics[selection_metric]  # Negative because sklearn maximizes scores

    single_candidate = len(config.train_candidates) == 1

    # 3. Nesting GridSearchCV inside cross_validate
    outer_cv = GroupKFold(n_splits=config.outer_folds)

    if single_candidate:
        # Apply single candidate params directly — skip GridSearchCV overhead
        base_pipeline.set_params(**{k: v[0] for k, v in parameter_grid[0].items()})
        try:
            cv_results = cross_validate(
                base_pipeline,
                X=X_train,
                y=y_train,
                groups=groups_train,
                cv=outer_cv,
                scoring=sklearn_scorer,
                n_jobs=get_available_cores(),
                return_estimator=True,
            )

            # 4. Extract outer fold metadata — single candidate, index always 0
            outer_fold_rows = []
            for idx in range(len(cv_results["estimator"])):
                outer_fold_rows.append(
                    {
                        "fold": idx + 1,
                        "selected_candidate_index": 0,
                        "selected_candidate_config": config.train_candidates[
                            0
                        ].model_dump(),
                        f"outer_{config.selection_metric}": float(
                            -cv_results["test_score"][idx]
                        ),
                    }
                )

            # 5. Final Fit for unseen holdout set predictions
            base_pipeline.fit(X_train, y_train)
            final_best_idx = 0

            if holdout_mask.any():
                holdout_metrics = cast(
                    dict[str, float],
                    scoring_function(
                        base_pipeline,
                        dataset.iloc[holdout_mask],
                        targets[holdout_mask],
                    ),
                )
            else:
                holdout_metrics = {}

        finally:
            rmtree(cache_dir)

    else:
        inner_cv = GroupKFold(n_splits=config.inner_folds)

        clf = GridSearchCV(
            estimator=base_pipeline,
            param_grid=parameter_grid,
            cv=inner_cv,
            scoring=sklearn_scorer,
            n_jobs=get_available_cores(),
        )

        try:
            cv_results = cross_validate(
                clf,
                X=X_train,
                y=y_train,
                groups=groups_train,
                cv=outer_cv,
                scoring=sklearn_scorer,
                n_jobs=get_available_cores(),
                return_estimator=True,
                params={"groups": groups_train},
            )

            # 4. Extract outer fold metadata cleanly from the native output
            outer_fold_rows = []
            for idx, fitted_grid in enumerate(cv_results["estimator"]):
                best_idx = int(fitted_grid.best_index_)
                outer_fold_rows.append(
                    {
                        "fold": idx + 1,
                        "selected_candidate_index": best_idx,
                        "selected_candidate_config": config.train_candidates[
                            best_idx
                        ].model_dump(),
                        f"outer_{config.selection_metric}": float(
                            -cv_results["test_score"][idx]
                        ),
                    }
                )

            # 5. Final Fit for unseen holdout set predictions
            clf.fit(X_train, y_train, groups=groups_train)
            final_best_idx = int(clf.best_index_)

            holdout_metrics = cast(
                dict[str, float],
                scoring_function(
                    clf.best_estimator_,
                    dataset.iloc[holdout_mask],
                    targets[holdout_mask],
                ),
            )

        finally:
            rmtree(cache_dir)

    return {
        "outer_fold_table": outer_fold_rows,
        "outer_mean_score": float(-np.mean(cv_results["test_score"])),
        "final_selection": {
            "best_candidate_index": final_best_idx,
            "best_candidate_config": config.train_candidates[
                final_best_idx
            ].model_dump(),
        },
        "holdout_metrics": {k: float(v) for k, v in holdout_metrics.items()},
    }


if __name__ == "__main__":
    config = NestedCVSettings()
    print("Executing nested CV with the following configuration:")
    rich.print(config)

    experiment_dir = create_experiment_directory(
        config.experiment_dir,
        add_time_dir=True,
    )
    config.save(experiment_dir / "config.json")

    results = run_nested_cv(config)
    save_metrics(results, experiment_dir / "results.json")
    with open(experiment_dir / "outer_fold_table.json", "w") as f:
        json.dump(results["outer_fold_table"], f, indent=4)
    print(f"Nested CV finished. Results saved to: {experiment_dir}")
