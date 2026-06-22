# DFT Δ-Learning

Bridging the accuracy-cost gap in quantum chemistry with Δ-Machine Learning.

## What is this project?

This project implements **Δ-Machine Learning** for predicting atomization energies using inexpensive baseline DFT calculations combined with ML corrections.

**The core idea**: Instead of running expensive hybrid DFT with an extensive basis set (e.g., TZP) on every molecule, we run a cheap baseline method (e.g., GFN-xTB or SZ-level DFT) and use a machine learning model to predict the correction needed to reach the high-fidelity result. This can reduce computational cost by orders of magnitude while maintaining chemical accuracy (~1 kcal/mol).

**Key features**:
- Nested cross-validation with cluster-based splits for model selection (no data leakage between similar molecules)
- Multiple molecular featurizers (Coulomb eigenvalues, sorted Coulomb matrices, SOAP)
- Multiple regression models (Ridge, Kernel Ridge, RBFSampler, Nyström)
- Support for direct prediction, delta learning, and baseline-as-input modes
- Built on the MultiXC-QM9 dataset (133k molecules, 228 energy columns)
- Comparison to GNN models (GCN, GINE, SchNet) with learned molecular representations

For even more details about the project, take a look at the [PROJECT.md](PROJECT.md) file, which contains an in-depth description of the project structure, the implemented models and featurizers, and the experiment configurations. The following sections will give you an overview how you can interact with this codebase and reproduce the experiments.

## Installation

First, clone the repository:

```bash
git clone https://gitlab.ethz.ch/yuanyi/dft-delta-learning.git
cd dft-delta-learning
```

This project uses `uv` for dependency management. **Make sure to have it installed.** See the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/) for installation instructions depending on your system.

When `uv` has been successfully installed, you can create a virtual environment and install the dependencies by running the following command in the project root directory:

```bash
uv sync
```

From there on all python scripts can be run using `uv run` followed by the script name, e.g. `uv run python src/dft_delta_learning/dataset/process_raw_data.py`.

If you need to add any new dependencies, this can be done using `uv add <package-name>`. Please use this **instead of** `pip install <package-name>` to ensure that the environment is properly updated.

## Dataset Setup
The preprocessed data is made available [on polybox](https://polybox.ethz.ch/index.php/s/ij56rodiWizXfG2). You can download the files and move them into the `data/` directory.

Alternatively, the raw datasets can be found here [https://doi.org/10.11583/DTU.c.6185986](https://doi.org/10.11583/DTU.c.6185986) at the bottom of the page. If you want to reproduce the experiments from the raw data, you can download all the relevant files there. These include the csv for atomization data and the zipped directory containing the `.xyz` files for the molecules, as well as the file containing the indices of failed calculations.

After you downloaded all the data and moved the files to `raw_data/` run the pre-processing script:

```bash
uv run python src/dft_delta_learning/dataset/process_raw_data.py
```

This reproduces the first data processing step in the `data/` directory, creating:
- `data/molecules.db` — ASE database of molecular structures
- `data/atomization.parquet` — Atomization energies across all functionals and basis sets
- `data/clusters.parquet` — Cluster assignments from BitBirch on ECFP4 fingerprints

## Running Experiments

The primary training entry point is `nested_cv.py`, which performs nested cross-validation with cluster-based splitting for model selection of the classical ML models: The configurations of these experiments are defined in the `configs/` directory and prefixed with `step...`

```bash
uv run python -m dft_delta_learning.training.nested_cv --config_file_path configs/step1a_pbe_model_selection.json
```

See `PROJECT.md` for detailed configuration examples and the full list of available models and featurizers. We are using `pydantic-settings` so all of these experiment configurations can be easily modified and extended via the command line or by creating new config files.

The GNN experiments can be run with `train.py` and the corresponding config files in `configs/` prefixed with `dl_step...`

## Results
The results to these experiment runs will be automatically saved in the `experiments/` directory, organized by experiment name and timestamp. We have published our results here on the [polybox](https://polybox.ethz.ch/index.php/s/s5T3HssCCGxP9ey) as well, so you can download them and move them into the `experiments/` directory to reproduce the plots in the poster and report (see `scripts/plot_experiments.py` for the plotting script).

## Development

We are using pre-commit to ensure code quality and consistency. To set up the pre-commit hooks, run the following command in the project root directory:

```bash
pre-commit install
```

**Make sure to run this command before making your first commit.** After running this command, the pre-commit hooks will automatically run before each commit, checking for code quality issues and formatting your code according to the defined standards.

### Code Quality

- **Format**: `uvx ruff format src`
- **Lint**: `uvx ruff check --fix src`
- **Typecheck**: `uvx ty check src/`

### Collaboration

If you want to add new features or make changes **please always create a new branch** using the following command:

```bash
git switch -c <branch-name>
# e.g. git switch -c add-tree-regressor
```

Any changes you make on this branch will be isolated from the main repository and ensure we do not accidentally break our code.

When you are done with your changes, you can **create a merge request to merge your branch into the main branch**. This allows us to review your changes and ensure that they meet our quality standards before merging them into the main codebase.
