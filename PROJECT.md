# DFT Delta-Learning Project

## Project Scope
The primary goal of this project is to bridge the accuracy-cost gap in quantum chemistry calculations by leveraging **$\Delta$-Machine Learning (Delta-Learning)**. Predicting chemically accurate molecular properties (e.g., atomization energies) via high-fidelity Density Functional Theory (DFT) or post-Hartree-Fock methods is computationally expensive and scales poorly for large datasets. This project explores using computationally inexpensive "baseline" quantum models (e.g., semi-empirical methods like xTB or minimal basis set DFT like SZ) combined with ML corrections to predict high-fidelity target properties.

## Research Questions
- **Feasibility & Accuracy:** Can we reach chemical accuracy (~1 kcal/mol) for high-fidelity molecular properties using only low-cost baseline approximations combined with ML?
- **Baseline Trade-offs:** How does the choice of the underlying baseline method (xTB vs. DFT with SZ/DZP basis sets) impact the prediction accuracy and computational efficiency of the $\Delta$-ML model?
- **Feature Engineering:** What molecular representations (e.g., Coulomb Matrices, SOAP via `dscribe`, structural properties) yield the best mapping between the baseline errors and the true target values?

## Data
We utilize data derived from the **MultiXC-QM9 dataset** (Nandi et al., 2023), which expands upon the standard QM9 dataset by calculating molecular energies across multiple DFT functionals and basis sets (SZ, DZP, TZP), alongside semi-empirical (xTB) methods.
- **Raw Data Location:** `raw_data/` (Download the raw xyz/csv files from the MultiXC-QM9 source).
- **Processed Artifacts:** `data/`
  - **`atomization.parquet`**: Contains all atomization energies for the molecules across the different functionals and fidelities (e.g., SZ, DZP, TZP, xTB).
  - **`molecules.db`**: Stores the raw molecular structures (e.g., atomic coordinates and elements). Note that currently, this database does not contain additional metadata or SMILES strings.

## Methods
- **Baselines:** We evaluate computationally cheap approximations to calculate initial property estimates:
  - Semi-empirical: **xTB**
  - Low-level DFT: **SZ** (Single-Zeta) or **DZP** (Double-Zeta Polarized) basis sets.
- **Delta-Learning Setups:** We explore multiple modeling approaches mapping molecular features to high-fidelity targets. The models can predict the true high-fidelity value directly (`target`), or they can predict the residual error of the baseline (`target - baseline`). Additionally, the low-fidelity baseline prediction can be appended as an input feature.
- **Available Molecule Featurizers:**
  - `coulomb_eigenvalues`: Computes the eigenspectrum of the Coulomb matrix. This provides a compact, permutationally and rotationally invariant representation, though it compresses some structural information.
  - `sorted_coulomb_matrix`: Computes the full Coulomb matrix and sorts its rows and columns by their L2 norm. This retains more spatial information and is specifically intended to be paired with non-linear kernels (e.g., Laplacian kernel based on the L1 metric, following Ramakrishnan et al.).
- **Available Models:**
  - `ridge`: Standard L2-regularized linear regression (Ridge Regression).
  - `kernel_ridge`: Kernel Ridge Regression configured to use the Laplacian kernel ($k(A, B) = \exp(- \gamma ||A - B||_1)$). This model is highly effective when paired with the `sorted_coulomb_matrix` featurizer.
  - `ridge_rbf_sampler`: Ridge Regression using Random Fourier Features (RBFSampler). Recommended for large datasets ($N > 5000$) as it transforms the kernel problem into an explicit linear model.
  - `kernel_ridge_nystrom`: Kernel Ridge Regression using the Nyström approximation. Recommended for very large datasets ($N > 10000$) to approximate the kernel matrix with a low-rank representation.

## Codebase Structure & Design Decisions
The core codebase is located in `src/dft_delta_learning/` and relies on strict type hinting and robust configuration management.
- **`configs/`**: Contains base configuration templates (JSON) for standard experiment runs. Use these as starting points or pass them directly to the training script.
- **`src/dft_delta_learning/config.py`**: Uses `pydantic-settings` as the backbone for experiment configuration, supporting overrides via CLI arguments and JSON files.
- **`src/dft_delta_learning/dataset/`**: Scripts and pipelines for processing the raw XYZ/CSV data into SQLite databases (`molecules.db`) and Parquet formats.
- **`src/dft_delta_learning/featurizers/`**: Logic for converting raw molecular objects into ML-ready features (e.g., `molecules.py` for Coulomb matrices) and handling DataFrame columns (`column_masking.py`).
- **`src/dft_delta_learning/pipeline/`**: Contains the factory logic (`factory.py`) and model definitions (`models.py`) to dynamically construct Scikit-Learn `Pipeline` objects based on the configuration.
- **`src/dft_delta_learning/training/`**: Logic for training the baseline models and conducting cross-validation (`baseline.py`).
- **`experiments/`**: (Top-level folder) All configurations and results are heavily tracked and versioned here using timestamps.

### Polymorphic Configuration System
The project uses Pydantic discriminated unions to ensure that hyperparameters are strictly isolated and validated for the chosen models and featurizers. This avoids bloated "kitchen-sink" configurations.

You can easily configure complex pipelines by passing a JSON file to the training script. For example, to run the Ramakrishnan approach (Sorted Coulomb Matrices + Kernel Ridge Regression):

**`configs/kernel_config.json`:**
```json
{
  "training_settings": {
    "molecule_featurizer": {
      "name": "sorted_coulomb_matrix",
      "n_atoms_max": 29
    },
    "model": {
      "name": "kernel_ridge",
      "alpha": 1e-5,
      "gamma": 0.001
    },
    "use_delta_ml": true
  }
}
```
**Execution:**
```bash
uv run python src/dft_delta_learning/training/baseline.py --config_file_path configs/kernel_config.json
```

### Running Parameter Sweeps
You can also systematically evaluate combinations of configurations using the sweep script. This approach runs isolated iterations, saving configurations, predictions, and a comprehensive parquet summary with nested metric lists.

**`configs/sweep_example.json`:**
```json
{
  "sweep_settings": {
    "runs": [
      {
        "molecule_featurizer": {"name": "coulomb_eigenvalues", "n_atoms_max": 29},
        "model": {"name": "ridge", "alpha": 1.0}
      },
      {
        "molecule_featurizer": {"name": "sorted_coulomb_matrix", "n_atoms_max": 29},
        "model": {"name": "ridge_rbf_sampler", "alpha": 1.0, "gamma": 0.001, "n_components": 500}
      },
      {
        "molecule_featurizer": {"name": "sorted_coulomb_matrix", "n_atoms_max": 29},
        "model": {"name": "kernel_ridge_nystrom", "alpha": 1.0, "gamma": 0.001, "n_components": 1000}
      }
    ]
  }
}
```

**Execution:**
```bash
uv run python src/dft_delta_learning/training/sweep.py --config_file_path configs/sweep_example.json
```

## Results & Experiment Log
*(Running log of experiments. Agents: append new results below.)*

- **[Date] - [Experiment Dir] - [Summary of Config & Interesting Findings]**
