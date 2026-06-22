# DFT Delta-Learning Project

## Project Scope
The primary goal of this project is to bridge the accuracy-cost gap in quantum chemistry calculations by leveraging **Δ-Machine Learning (Delta-Learning)**. Predicting chemically accurate molecular properties (e.g., atomization energies) via high-fidelity Density Functional Theory (DFT) or post-Hartree-Fock methods is computationally expensive and scales poorly for large datasets. This project explores using computationally inexpensive "baseline" quantum models (e.g., semi-empirical methods like GFN-xTB or minimal basis set DFT with SZ or DZP basis sets) combined with ML corrections to predict high-fidelity target properties.

## Research Questions
- **Feasibility & Accuracy:** Can we reach chemical accuracy (~1 kcal/mol) when predicting atomization energies using only low-cost baseline approximations combined with ML?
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
  - `soap`: Smooth Overlap of Atomic Positions (SOAP) descriptor from DScribe. Computes a local atomic environment representation using a Gaussian-type orbital expansion, encoding each atom's neighborhood up to a cutoff radius. The power spectrum (average over atoms) yields a global, rotationally invariant fingerprint. Configurable via species, cutoff radius (`r_cut`), radial basis functions (`n_max`), and spherical harmonics degree (`l_max`).
- **Available Models:**
  - `ridge`: Standard L2-regularized linear regression (Ridge Regression).
  - `kernel_ridge`: Kernel Ridge Regression configured to use the Laplacian kernel ($k(A, B) = \exp(- \gamma ||A - B||_1)$). This model is highly effective when paired with the `sorted_coulomb_matrix` featurizer but scales very poorly to the full size of the dataset. Avoid using this mode for large datasets (N > 5000) due to O(N³) complexity.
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
- **`src/dft_delta_learning/deep_learning/`**: Deep learning models — PyTorch/PyG implementations with single-run training.
  - **`deep_learning/models.py`**: Pydantic configs for DL models (SchNet, GCN, GINE).
  - **`deep_learning/model_impl.py`**: nn.Module implementations with training loops.
  - **`deep_learning/dataloader.py`**: Data conversion (SMILES→graph, ASE Atoms→PyG Data).
  - **`deep_learning/train.py`**: Single-run DL training with cluster-aware splitting.

### Feature and Target Standardization
Both feature and target values are standardized before model fitting to improve convergence and numerical stability:
- **Feature standardization**: A :class:`~sklearn.preprocessing.StandardScaler` step is placed after ``column_masking`` in the sklearn :class:`~sklearn.pipeline.Pipeline`, standardizing all molecular feature columns to zero mean and unit variance.
- **Target standardization**: :class:`~sklearn.compose.TransformedTargetRegressor` wraps each regressor with a :class:`~sklearn.preprocessing.StandardScaler` on the target, automatically inverse-transforming predictions back to the original energy scale during ``.predict()``.
- **Implementation**: Standardization is applied in ``factory.py`` (nested CV). Feature scaling is added as a ``scaler`` step in the pipeline; target scaling is handled in :func:`build_model`, which wraps every regressor in a ``TransformedTargetRegressor`` uniformly — including the inner ``Pipeline`` objects used by RBFSampler and Nyström approximations.
- **Cross-validation safety**: The target scaler is cloned and fit independently within each CV fold, preventing data leakage. Predictions are automatically inverse-transformed, so all evaluation metrics remain in the original target units.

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
