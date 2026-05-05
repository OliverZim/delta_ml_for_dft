"""Sweep entry point for running multiple configuration combinations."""

import polars as pl
import rich

from dft_delta_learning.config import SweepExperimentSettings, TrainSettings
from dft_delta_learning.training.baseline import train
from dft_delta_learning.utils import create_experiment_directory, save_metrics


def run_sweep(config: SweepExperimentSettings) -> None:
    """Run the parameter sweep.

    Args:
        config: Sweep experiment settings.
    """
    sweep_dir = create_experiment_directory(
        config.experiment_dir / "sweep",
        add_time_dir=True,
    )
    config.save(sweep_dir / "sweep_config.json")
    print(f"Starting sweep in directory: {sweep_dir}")

    run_configs = config.sweep_settings.runs
    total_runs = len(run_configs)

    print(f"Total runs to evaluate: {total_runs}")

    all_results = []

    for i, run_settings in enumerate(run_configs, start=1):
        run_name = f"run_{i:03d}"
        run_dir = sweep_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Validate the configuration
            _ = TrainSettings.model_validate(run_settings.model_dump())
        except ValueError as e:
            print(f"Skipping {run_name} due to configuration error: {e}")
            continue

        with open(run_dir / "config.json", "w") as f:
            f.write(run_settings.model_dump_json(indent=4))

        print(f"--- Running {run_name} ---")
        try:
            metrics = train(run_settings)
            save_metrics(metrics, run_dir / "results.json")

            # Flatten config and metrics for summary
            result_row = {
                "run_id": i,
                "run_name": run_name,
                # Featurizer details
                "featurizer": run_settings.molecule_featurizer.name,
                "featurizer_n_atoms_max": (
                    run_settings.molecule_featurizer.n_atoms_max
                ),
                # Model details
                "model": run_settings.model.name,
                "model_alpha": run_settings.model.alpha,
                "model_gamma": getattr(run_settings.model, "gamma", None),
                # Other flags
                "use_baseline_as_input": run_settings.use_baseline_as_input,
                "use_delta_ml": run_settings.use_delta_ml,
            }

            # Add all metrics to the row
            result_row.update(metrics)
            all_results.append(result_row)

        except Exception as e:
            print(f"Error during {run_name}: {e}")

    if all_results:
        df = pl.DataFrame(all_results)
        summary_path = sweep_dir / "sweep_summary.parquet"
        df.write_parquet(summary_path)
        print(f"Sweep finished. Summary saved to {summary_path}")
        rich.print(
            df.select(
                "run_id",
                "run_name",
                "featurizer",
                "model",
                "test_mae_mean",
                "holdout_mae",
            )
        )
    else:
        print("No runs successfully finished.")


if __name__ == "__main__":
    config = SweepExperimentSettings()
    run_sweep(config)
