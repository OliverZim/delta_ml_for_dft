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
- **ML Frameworks:** Scikit-Learn and DeepChem are used to train the $\Delta$-correction models. Molecular featurization is handled via tools like `dscribe`.
- **Delta-Learning Setups:** We explore multiple modeling approaches mapping molecular features to high-fidelity targets:
  - **Features:** Currently using Coulomb Matrix eigenvalues to represent the molecules.
  - **Inputs:** The model can either use only the molecular features (direct ML), or it can incorporate the low-fidelity baseline prediction as an additional input feature.
  - **Targets:** The models can either predict the true high-fidelity value directly (`target`), or they can be trained to predict the residual error of the baseline (`target - baseline`), which is the core of the $\Delta$-ML approach.

## Codebase Structure & Design Decisions
The core codebase is located in `src/dft_delta_learning/` and relies on strict type hinting and robust configuration management.
- **`src/dft_delta_learning/config.py`**: Uses `pydantic-settings` as the backbone for experiment configuration, supporting overriding via CLI arguments and JSON files. Defines schemas for `TrainSettings` (e.g., CV folds, delta ML toggles) and `DataSettings` (baseline vs target columns).
- **`src/dft_delta_learning/dataset/`**: Scripts and pipelines for processing the raw XYZ/CSV data into SQLite databases (`molecules.db`) and Parquet formats.
- **`src/dft_delta_learning/featurizers/`**: Logic for converting raw molecular objects into ML-ready features (column masking, etc.).
- **`src/dft_delta_learning/training/`**: Logic for training the baseline models and conducting cross-validation on the ML models.
- **`experiments/`**: (Top-level folder) All configurations and results are heavily tracked and versioned here using timestamps.

## Results & Experiment Log
*(Running log of experiments. Agents: append new results below.)*

- **[Date] - [Experiment Dir] - [Summary of Config & Interesting Findings]**
