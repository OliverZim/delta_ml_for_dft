# DFT Delta-Learning Project

## Project Scope
The primary goal of this project is to bridge the accuracy-cost gap in quantum chemistry calculations by leveraging **Δ-Machine Learning (Delta-Learning)**. Predicting chemically accurate molecular properties (e.g., atomization energies) via high-fidelity Density Functional Theory (DFT) or post-Hartree-Fock methods is computationally expensive and scales poorly for large datasets. This project explores using computationally inexpensive "baseline" quantum models (e.g., semi-empirical methods like GFN-xTB or minimal basis set DFT like SZ) combined with ML corrections to predict high-fidelity target properties.

## Research Questions
- **Feasibility & Accuracy:** Can we reach chemical accuracy (~1 kcal/mol) for high-fidelity molecular properties using only low-cost baseline approximations combined with ML?
- **Baseline Trade-offs:** How does the choice of the underlying baseline method (xTB vs. DFT with SZ/DZP basis sets) impact the prediction accuracy and computational efficiency of the Δ-ML model?
- **Feature Engineering:** What molecular representations (e.g., Coulomb Matrices via `dscribe`) yield the best mapping between the baseline errors and the true target values?

## Data
We utilize data derived from the **MultiXC-QM9 dataset** (Nandi et al., 2023), which expands upon the standard QM9 dataset by calculating molecular energies across multiple DFT functionals and basis sets (SZ, DZP, TZP), alongside semi-empirical (GFN-xTB) methods.
- **Raw Data Location:** `raw_data/` (Download the raw xyz/csv files from the MultiXC-QM9 source: [DOI: 10.11583/DTU.c.6185986](https://doi.org/10.11583/DTU.c.6185986)).
- **Processed Artifacts:** `data/`
  - **`atomization.parquet`**: Contains all atomization energies for the molecules across the different functionals and fidelities (e.g., SZ, DZP, TZP, xTB).
  - **`molecules.db`**: Stores the raw molecular structures (atomic coordinates and elements) as an ASE SQLite database.
  - **`clusters.parquet`**: SMILES-to-cluster-ID mapping from BitBirch clustering on ECFP4 fingerprints.

## Methods
- **Baselines:** We evaluate computationally cheap approximations to calculate initial property estimates:
  - Semi-empirical: **GFN-xTB**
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

### Available Deep Learning Models
- `schnet`: SchNet 3D geometric GNN using atomic numbers and 3D positions from ASE Atoms.
- `gcn`: Graph Convolutional Network using 2D molecular graphs built from SMILES via RDKit. Extracts 8-dim atom features (atomic number, degree, formal charge, hybridization, etc.).
- `gine`: Graph Isomorphism Network with Edge features — extends GCN with 8-dim bond features (bond type, conjugation, ring membership, stereochemistry).

## Codebase Structure & Design Decisions
The core codebase is located in `src/dft_delta_learning/` and relies on strict type hinting and robust configuration management.
- **`configs/`**: Contains base configuration templates (JSON) for standard experiment runs. Use these as starting points or pass them directly to the training script.
- **`src/dft_delta_learning/config.py`**: Uses `pydantic-settings` as the backbone for experiment configuration, supporting overrides via CLI arguments and JSON files.
- **`src/dft_delta_learning/dataset/`**: Scripts and pipelines for processing raw data and BitBirch clustering. **Shared across classical and deep learning.**
- **`src/dft_delta_learning/evaluation/`**: Metrics and scoring helpers. **Shared.**
- **`src/dft_delta_learning/splitting/`**: Cluster-aware train/val/test split utilities. **Shared.**
- **`src/dft_delta_learning/classical_ml/`**: Classical ML pipeline — featurizers (Coulomb matrices, SOAP), sklearn-based models (Ridge, KRR, RBFSampler, Nyström), and nested cross-validation. Includes a single-candidate shortcut that bypasses GridSearchCV when only one model is configured.
  - **`classical_ml/featurizers/`**: Molecule featurizers for classical ML.
  - **`classical_ml/models.py`**: Pydantic configs for sklearn models.
  - **`classical_ml/factory.py`**: Pipeline construction (featurizer → column_masking → scaler → model) with built-in feature and target standardization.
  - **`classical_ml/training/nested_cv.py`**: Primary training entry point with GroupKFold CV.
  - **`classical_ml/training/size_split.py`**: Size-based generalization experiment.
- **`src/dft_delta_learning/deep_learning/`**: Deep learning models — PyTorch/PyG implementations with single-run training.
  - **`deep_learning/models.py`**: Pydantic configs for DL models (SchNet, GCN, GINE).
  - **`deep_learning/model_impl.py`**: nn.Module implementations with training loops.
  - **`deep_learning/dataloader.py`**: Data conversion (SMILES→graph, ASE Atoms→PyG Data).
  - **`deep_learning/train.py`**: Single-run DL training with cluster-aware splitting.
  - **`deep_learning/size_split.py`**: Size-based generalization experiment for DL models.

### Feature and Target Standardization
Both feature and target values are standardized before model fitting to improve convergence and numerical stability:
- **Feature standardization**: A :class:`~sklearn.preprocessing.StandardScaler` step is placed after ``column_masking`` in the sklearn :class:`~sklearn.pipeline.Pipeline`, standardizing all molecular feature columns to zero mean and unit variance.
- **Target standardization**: :class:`~sklearn.compose.TransformedTargetRegressor` wraps each regressor with a :class:`~sklearn.preprocessing.StandardScaler` on the target, automatically inverse-transforming predictions back to the original energy scale during ``.predict()``.
- **Implementation**: Standardization is applied in both ``factory.py`` (nested CV) and ``size_split.py`` (size-based splits). Feature scaling is added as a ``scaler`` step in the pipeline; target scaling is handled in :func:`build_model`, which wraps every regressor in a ``TransformedTargetRegressor`` uniformly — including the inner ``Pipeline`` objects used by RBFSampler and Nyström approximations.
- **Cross-validation safety**: The target scaler is cloned and fit independently within each CV fold, preventing data leakage. Predictions are automatically inverse-transformed, so all evaluation metrics remain in the original target units.

### Scalable Kernel Approximation Methods
For large datasets (N > 5000), standard Kernel Ridge Regression becomes computationally intractable due to O(N³) complexity. The following scalable approximation methods are available:
- **RBFSampler**: Uses Random Fourier Features to transform the kernel problem into an explicit linear model. Recommended for N > 5000.
- **Nyström**: Uses low-rank approximation (inducing points) to approximate the kernel matrix. Recommended for N > 10000. Closer to exact kernel behavior than RBFSampler.

### Nested Cross-Validation with BitBirch Cluster Splitting
The nested CV module (`src/dft_delta_learning/training/nested_cv.py`) is the primary training entry point. It provides model selection using:
- **BitBirch Clusters**: Uses cluster labels from `data/clusters.parquet`, joined by SMILES from `data/atomization.parquet`. Clusters are computed via BitBirch on ECFP4 fingerprints with an adaptive iSIM-based threshold.
- **GroupKFold**: Uses cluster IDs as groups for both outer and inner CV loops, ensuring clusters do not leak across splits.
- **Model Selection**: Evaluates multiple candidate featurizer/model configurations in each inner loop, selecting the best based on an inner CV metric (default: MAE).
- **Shared Data Settings**: `target`, `baseline`, `use_delta_ml`, and `use_baseline_as_input` are shared across candidates to keep the dataset consistent.
- **Precomputed Feature Caching**: Molecular featurizers are computed once per unique featurizer config on the full dataset, saved to temporary parquet files, and loaded on-demand per fold via `PrecomputedFeatureSelector`. This avoids redundant DScribe computation across all CV splits.
- **Holdout by Small Clusters**: Clusters with fewer than `holdout_cluster_min_size` molecules (default: 1000) are excluded from CV and used only for a final holdout evaluation.
- **Output**: Per-fold outer metrics and selected configs, weighted summaries, inner CV summaries, and holdout metrics.
- **Single-Candidate Shortcut**: When only one candidate model is provided, the inner CV loop (GridSearchCV) is bypassed entirely — the pipeline is evaluated directly via ``cross_validate``. This avoids ``inner_folds × outer_folds`` redundant fits (e.g., 15 wasted GridSearchCV runs for a 5×3 nested CV when there is nothing to compare). The returned dictionary shape is identical to the multi-candidate path, so downstream consumers are unaffected.

**`configs/nested_cv_example.json`:**
```json
{
  "data": {
    "molecules": "data/molecules.db",
    "labels": "data/atomization.parquet",
    "clusters": "data/clusters.parquet",
    "target": "PKZB_TZP",
    "baseline": null
  },
  "use_baseline_as_input": false,
  "use_delta_ml": false,
  "train_candidates": [
    {
      "molecule_featurizer": {"name": "sorted_coulomb_matrix", "n_atoms_max": 29},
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
  ],
  "outer_folds": 5,
  "inner_folds": 3,
  "holdout_cluster_min_size": 1000,
  "selection_metric": "mae",
  "random_state": 42,
  "experiment_dir": "experiments/nested_cv"
}
```

**Execution:**
```bash
uv run python -m dft_delta_learning.training.nested_cv --config_file_path configs/nested_cv_example.json
```

### Polymorphic Configuration System
The project uses Pydantic discriminated unions to ensure that hyperparameters are strictly isolated and validated for the chosen models and featurizers. This avoids bloated "kitchen-sink" configurations.

You can easily configure complex pipelines by passing a JSON file to the training script.

### Running Parameter Sweeps
You can also systematically evaluate combinations of configurations using the sweep script. This approach runs isolated iterations, saving configurations, predictions, and a comprehensive parquet summary with nested metric lists.

## Results & Experiment Log
*(Running log of experiments. Agents: append new results below.)*

### 2026-05-22 — Model Selection: PBE (baseline) → PBE0 (target)
**Goal:** Compare featurizers (Coulomb eigenvalues, sorted Coulomb matrix, SOAP) and models (Ridge, RBFSampler, Nystrom), and evaluate delta-ML vs direct prediction vs baseline-as-input.

**Setup:**
- Baseline: `PBE_DZP`, Target: `PBE0_TZP`
- Dataset: 133k molecules, 81 clusters (BitBirch/ECFP4)
- Nested CV: 5 outer folds, 3 inner folds, holdout clusters < 1000 molecules
- Scalable models only (no classical Kernel Ridge)

**Exp 1 — Model Selection (delta ML, no baseline input):**
- Config: `configs/exp1_model_selection.json`
- Output: `experiments/exp1_model_selection/20260522_183120`
- Best model (selected in all 5 outer folds): **SOAP + Ridge(alpha=1.0)**
  - SOAP params: species=[H,C,N,O,F], r_cut=6.0, n_max=4, l_max=4
   - Outer mean MAE: **0.0345 eV** (~0.80 kcal/mol)
   - Holdout target MAE: **0.0429 eV** (~0.99 kcal/mol)

**Exp 2 — Direct Prediction (best model, no delta ML):**
- Config: `configs/exp2_direct_prediction.json`
- Output: `experiments/exp2_direct_prediction/20260522_191820`
- Model: SOAP + Ridge(alpha=1.0)
   - Outer mean MAE: **0.391 eV** (~9.02 kcal/mol)
   - Holdout MAE: **0.473 eV** (~10.9 kcal/mol)

**Exp 3 — Delta ML + Baseline as Input (best model):**
- Config: `configs/exp3_delta_with_baseline_input.json`
- Output: `experiments/exp3_delta_with_baseline_input/20260522_192153`
- Model: SOAP + Ridge(alpha=1.0)
   - Outer mean MAE: **0.0257 eV** (~0.59 kcal/mol)
   - Holdout target MAE: **0.0308 eV** (~0.71 kcal/mol)

**Key Findings:**
1. **Delta ML dramatically outperforms direct prediction** (0.026 vs 0.391 eV MAE — ~15× better).
2. **Adding baseline as an input feature improves delta ML** (0.026 vs 0.035 eV MAE).
3. **SOAP was the best featurizer** in this comparison, selected over Coulomb eigenvalues and sorted Coulomb matrix in all outer folds.
4. **Ridge(alpha=1.0) was sufficient** — the more complex RBFSampler and Nystrom candidates were never selected.
5. **Holdout performance** (rare scaffolds) is slightly worse than CV performance but follows the same ranking.

**Note on scalability:** The initial runs failed due to memory exhaustion from `n_jobs=-1` with SOAP on 130k molecules. Parallelism was reduced to `n_jobs=2` in both featurizers and GridSearchCV to stay within 16GB RAM.
