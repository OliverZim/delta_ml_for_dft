# DFT Δ-Learning

Bridging the accuracy-cost gap in quantum chemistry with Δ-Machine Learning.

## What is this project?

This project implements **Δ-Machine Learning** for predicting high-fidelity quantum chemistry properties (atomization energies) using inexpensive baseline calculations combined with ML corrections.

**The core idea**: Instead of running expensive high-level DFT (e.g., TZP basis set) on every molecule, we run a cheap baseline method (e.g., GFN-xTB or SZ-level DFT) and use a machine learning model to predict the *correction* needed to reach the high-fidelity result. This can reduce computational cost by orders of magnitude while maintaining chemical accuracy (~1 kcal/mol).

**Key features**:
- Nested cross-validation with cluster-based splits (no data leakage between similar molecules)
- Multiple molecular featurizers (Coulomb eigenvalues, sorted Coulomb matrices)
- Multiple regression models (Ridge, Kernel Ridge, RBFSampler, Nyström)
- Support for direct prediction, delta learning, and baseline-as-input modes
- Built on the MultiXC-QM9 dataset (133k molecules, 228 energy columns)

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

From there on all python scripts can be run using `uv run` followed by the script name, e.g. `uv run python src/dft_delta_learning/dataset/process_raw_data.py`. You can also start a Jupyter notebook server using `uv run --with jupyter jupyter lab` and open the notebooks in the `notebooks/` directory.

If you need to add any new dependencies, this can be done using `uv add <package-name>`. Please use this **instead of** `pip install <package-name>` to ensure that the environment is properly updated.

## Dataset Setup

The raw datasets can be found here [https://doi.org/10.11583/DTU.c.6185986](https://doi.org/10.11583/DTU.c.6185986) at the bottom of the page. If you want to reproduce the experiments from the raw data, you can download all the relevant files there. These include the csv for atomization data and the zipped directory containing the `.xyz` files for the molecules.

After you downloaded all the data and moved the files to `raw_data/` run the pre-processing script:

```bash
uv run python src/dft_delta_learning/dataset/process_raw_data.py
```

This reproduces the first data processing step in the `data/` directory, creating:
- `data/molecules.db` — ASE database of molecular structures
- `data/atomization.parquet` — Atomization energies across all functionals and basis sets
- `data/clusters.parquet` — Cluster assignments from BitBirch on ECFP4 fingerprints

## Running Experiments

The primary training entry point is `nested_cv.py`, which performs nested cross-validation with cluster-based splitting:

```bash
uv run python -m dft_delta_learning.training.nested_cv --config_file_path configs/nested_cv_example.json
```

See `PROJECT.md` for detailed configuration examples and the full list of available models and featurizers.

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
