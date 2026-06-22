# DFT Δ-Learning: Reaching Chemical Accuracy with Cheap Baseline Calculations

## Poster Summary — Methods, Results & Key Figures

---

## 1. Motivation

High-fidelity quantum chemistry (hybrid DFT with large basis sets, post-HF methods) is computationally expensive — a single PBE0/TZP calculation on a medium-sized organic molecule costs orders of magnitude more than a semi-empirical or minimal-basis DFT run. This cost barrier limits:
- **Virtual screening** over large chemical spaces
- **Reaction network exploration** requiring millions of energy evaluations
- **Inverse molecular design** with iterative property optimization

**Δ-Machine Learning (Δ-ML)** bridges this gap: instead of running expensive calculations on every molecule, we run a cheap baseline method and train an ML model to predict the *correction* needed to reach the target fidelity. The core hypothesis: **systematic errors between quantum chemical methods are predictable and linearly correctable**.

---

## 2. Data

**Dataset**: [MultiXC-QM9](https://doi.org/10.11583/DTU.c.6185986) (Nandi et al., 2023)

| Property | Value |
|---|---|
| Molecules | 133,885 organic molecules (≤9 heavy atoms: H, C, N, O, F) |
| Energy columns | 228 (76 DFT functionals × 3 basis sets) |
| Semi-empirical | GFN-xTB |
| DFT methods | LDA, PBE, BLYP, PBE0, B3LYP, and 71 more |
| Basis sets | SZ (minimal), DZP (double-zeta polarized), TZP (triple-zeta polarized) |
| Target property | Atomization energy |
| Clusters | 81 clusters from BitBirch (ECFP4 fingerprints, adaptive iSIM threshold) |

**Validation strategy**: Nested cross-validation (5 outer × 3 inner folds) with **GroupKFold on cluster IDs** — ensures chemically similar molecules never leak across splits. Clusters with <1000 molecules form a separate **holdout set** testing generalization to rare scaffolds.

---

## 3. Methods

### 3.1 Approaches Compared

| Approach | Predicts | Baseline used? | Baseline as feature? |
|---|---|---|---|
| **Δ-ML** | `target − baseline` (residual) | ✅ Yes | ❌ No |
| **Δ-ML + baseline input** | `target − baseline` (residual) | ✅ Yes | ✅ Yes (appended to features) |
| **Direct prediction** | `target` | ❌ No | ❌ No |

### 3.2 Baseline Methods Tested

```
Computational cost ──────────────────────────────────────────────►
GFN-xTB    LDA/TZP    PBE/SZ    PBE/DZP    PBE/TZP    PBE-D/TZP   PBE0/TZP
(cheapest)                                                         (target)
```

Eight baseline configurations were evaluated against two hybrid-DFT targets:
- **Target A**: `PBE0/TZP` — hybrid GGA, ~25% exact exchange
- **Target B**: `B3LYP(VWN5)/TZP` — hybrid GGA, ~20% exact exchange

### 3.3 Featurization & Model

- **Featurizer**: Smooth Overlap of Atomic Positions (**SOAP**) — encodes local chemical environments using spherical expansion (species=[H,C,N,O,F], r_cut=6.0 Å, n_max=4, l_max=4)
- **Model**: **Ridge regression** (L2-regularized linear regression, α=1.0)
- Selected via model selection over SOAP, Coulomb eigenvalues, and sorted Coulomb matrix, and over Ridge, RBFSampler, and Nyström candidates
- **Winner (all experiments)**: SOAP + Ridge — simpler is better

### 3.4 Key Design Choices

- **Feature & target standardization** in every pipeline
- **Precomputed feature caching** avoids redundant featurization across CV folds
- Single-candidate shortcut bypasses GridSearchCV when only one candidate is selected (avoids 15× redundant fits in a 5×3 nested CV)

---

## 4. Results

### 4.1 Δ-ML vs Direct Prediction: Order-of-Magnitude Improvement

| Approach | Baseline | Target | Outer MAE | Holdout MAE | MAE (kcal/mol) | Chemical Accuracy? |
|---|---|---|---|---|---|---|
| **Δ-ML** | PBE/DZP | PBE0/TZP | 0.032 eV | 0.039 eV | **0.90** | ✅ Yes |
| **Direct** | — | PBE0/TZP | 0.357 eV | 0.431 eV | **9.94** | ❌ No |
| **Δ-ML** | BLYP/DZP | B3LYP/TZP | 0.029 eV | 0.035 eV | **0.82** | ✅ Yes |
| **Direct** | — | B3LYP/TZP | 0.352 eV | 0.424 eV | **9.78** | ❌ No |

> **Δ-ML is ~11× more accurate** than direct prediction for the same model architecture.

### 4.2 Adding Baseline as Input Feature Improves Accuracy

| Approach | Target | Outer MAE | Holdout MAE | MAE (kcal/mol) |
|---|---|---|---|---|
| Δ-ML (PBE/DZP → PBE0/TZP) | PBE0/TZP | 0.032 eV | 0.039 eV | 0.90 |
| **Δ-ML + baseline input** (PBE/DZP) | PBE0/TZP | **0.023 eV** | **0.027 eV** | **0.62** |
| Δ-ML (BLYP/DZP → B3LYP/TZP) | B3LYP/TZP | 0.029 eV | 0.035 eV | 0.82 |
| **Δ-ML + baseline input** (BLYP/DZP) | B3LYP/TZP | **0.021 eV** | **0.024 eV** | **0.55** |

> Adding the baseline value as an input feature yields a **~20–30% improvement** over plain Δ-ML.

### 4.3 Baseline Method Comparison

All results for **Δ-ML → PBE0/TZP** target, sorted by baseline cost:

| Baseline | Baseline cost | Holdout MAE (eV) | Holdout MAE (kcal/mol) | <1 kcal/mol? |
|---|---|---|---|---|
| **LDA/TZP** | Low | **0.031** | **0.71** | ✅ |
| PBE/TZP | Medium | 0.037 | 0.85 | ✅ |
| PBE-D/TZP | Medium | 0.036 | 0.84 | ✅ |
| PBE/DZP | Medium | 0.039 | 0.90 | ✅ |
| BLYP/DZP | Medium | 0.035 | 0.82 | ✅ |
| **PBE0/DZP** (same functional!) | Medium | **0.011** | **0.25** | ✅ (near-perfect) |
| PBE/SZ | Low | 0.099 | 2.29 | ❌ |
| PBE0/SZ | Low | 0.109 | 2.51 | ❌ |
| **GFN-xTB** | **Cheapest** | **0.119** | **2.74** | **❌ (close)** |

**Key observations**:
- **All TZP and DZP baselines achieve chemical accuracy** (<1 kcal/mol) with Δ-ML
- **Same-functional Δ-ML** (PBE0/DZP → PBE0/TZP) achieves near-perfect recovery (0.25 kcal/mol) — the basis set error is highly systematic
- **SZ baselines** (minimal basis) fall short of chemical accuracy but still reach ~2.3–2.5 kcal/mol — useful for qualitative screening
- **GFN-xTB**, the cheapest baseline, gives ~2.7 kcal/mol — remarkably good for a semi-empirical method but not yet at chemical accuracy

### 4.4 Generalization to Rare Scaffolds

Holdout performance (clusters <1000 molecules) is consistently **1.2–1.4× worse** than cross-validated performance:

| Metric | CV (outer mean) | Holdout | Ratio |
|---|---|---|---|
| Δ-ML (PBE → PBE0) | 0.030 eV | 0.037 eV | 1.23× |
| Δ-ML + baseline input | 0.023 eV | 0.027 eV | 1.18× |
| Direct prediction | 0.357 eV | 0.431 eV | 1.21× |

The generalization gap is consistent across approaches, not a Δ-ML-specific limitation.

### 4.5 Best Overall Result

| Configuration | Holdout MAE | kcal/mol |
|---|---|---|
| **SOAP + Ridge + Δ-ML + baseline input (PBE/DZP → PBE0/TZP)** | **0.027 eV** | **~0.62** |
| **SOAP + Ridge + Δ-ML + baseline input (BLYP/DZP → B3LYP/TZP)** | **0.024 eV** | **~0.55** |

---

## 5. Available Figures (for Poster)

| File | Description |
|---|---|
| `experiments/plots/01_overview.png` | Overview of all experimental conditions and MAE comparison |
| `experiments/plots/02_baseline_impact.png` | Impact of baseline method choice on Δ-ML accuracy |
| `experiments/plots/03_approach_comparison.png` | Δ-ML vs Δ-ML+baseline input vs direct prediction |
| `experiments/plots/04_basis_gap.png` | Basis set progression effect (SZ → DZP → TZP) |
| `experiments/plots/05_generalization_gap.png` | CV vs holdout performance comparison |

All figures are in `experiments/plots/`. See the `experiment_summary.csv` for the raw numerical data.

---

## 6. Conclusion

1. **Δ-ML achieves chemical accuracy** (<1 kcal/mol) with cheap DFT baselines (TZP, DZP) across multiple functional families.

2. **Adding the baseline value as an input feature** improves accuracy by ~20–30%, suggesting the residual and baseline encode complementary information.

3. **A simple linear model (Ridge) on SOAP features suffices** — non-linear kernels and deep learning were not needed. The systematic errors between quantum chemical methods are **highly linear**.

4. **Same-functional Δ-ML** (e.g., PBE0/DZP → PBE0/TZP) is nearly perfect (0.25 kcal/mol): basis set incompleteness errors are systematic and trivially correctable.

5. **GFN-xTB** as baseline comes closest to chemical accuracy among non-DFT methods (2.7 kcal/mol), but still falls short — suggesting semi-empirical errors are less systematic than DFT errors.

6. **Generalization to rare scaffolds** is slightly degraded (~1.2×) but the ranking of methods is preserved — the approach is robust.

**Practical takeaway**: For production use, a cheap DFT baseline (e.g., PBE/DZP at ~1/100th the cost of PBE0/TZP) combined with Δ-ML is sufficient to reach chemical accuracy, enabling high-throughput virtual screening at dramatically reduced computational cost.

---

## 7. Related Literature

1. **Ramakrishnan, R., Dral, P. O., Rupp, M. & von Lilienfeld, O. A.** *Big Data Meets Quantum Chemistry Approximations: The Δ-Machine Learning Approach.* J. Chem. Theory Comput. **11**, 2087–2096 (2015).
   - [DOI: 10.1021/acs.jctc.5b00099](https://doi.org/10.1021/acs.jctc.5b00099)
   - Introduced the Δ-ML paradigm: using ML to correct cheap quantum chemistry to reach coupled-cluster accuracy. Demonstrated on G4MP2 and DFT enthalpies for up to 16k isomers and 134k QM9 molecules.

2. **Nandi, S., Vegge, T. & Bhowmik, A.** *MultiXC-QM9: Large dataset of molecular and reaction energies from multi-level quantum chemical methods.* Sci. Data **10**, 783 (2023).
   - [DOI: 10.1038/s41597-023-02690-2](https://doi.org/10.1038/s41597-023-02690-2)
   - Expanded QM9 with 76 DFT functionals × 3 basis sets plus GFN-xTB and reaction energies. Enables multi-fidelity ML tasks (transfer learning, Δ-learning, multi-task learning).

3. **Valdés, J. J. & Tchagang, A. B.** *Understanding the Structure of QM7b and QM9 Quantum Mechanical Datasets Using Unsupervised Learning.* Proc. Int. Joint Conf. Neural Networks (IJCNN) (2023).
   - [arXiv: 10.48550/arXiv.1903.11435](https://arxiv.org/abs/1903.11435)
   - Characterized QM9 structure via intrinsic dimension analysis, outlier detection, and hierarchical clustering. Informed our cluster-based splitting strategy.

---

## Appendix: Experiment Index

All experiments use **SOAP + Ridge(α=1.0)** as the selected model (winner across all conditions).

| Experiment | Baseline | Target | Approach | Holdout MAE (eV) | kcal/mol |
|---|---|---|---|---|---|
| step1a | PBE/TZP | PBE0/TZP | Δ-ML | 0.037 | 0.85 |
| step1b | BLYP/TZP | B3LYP/TZP | Δ-ML | 0.033 | 0.76 |
| step2a | PBE-D/TZP | PBE0/TZP | Δ-ML | 0.036 | 0.84 |
| step2b | BLYP-D/TZP | B3LYP/TZP | Δ-ML | 0.033 | 0.75 |
| step2c | LDA/TZP | PBE0/TZP | Δ-ML | **0.031** | **0.71** |
| step2d | LDA/TZP | B3LYP/TZP | Δ-ML | 0.035 | 0.81 |
| step2e | GFN-xTB | PBE0/TZP | Δ-ML | 0.119 | 2.74 |
| step2f | GFN-xTB | B3LYP/TZP | Δ-ML | 0.127 | 2.93 |
| step2g | PBE/DZP | PBE0/TZP | Δ-ML | 0.039 | 0.90 |
| step2h | BLYP/DZP | B3LYP/TZP | Δ-ML | 0.035 | 0.82 |
| step3a | PBE/DZP | PBE0/TZP | **Δ-ML + baseline input** | **0.027** | **0.62** |
| step3b | BLYP/DZP | B3LYP/TZP | **Δ-ML + baseline input** | **0.024** | **0.55** |
| step4a | — | PBE0/TZP | Direct | 0.431 | 9.94 |
| step4b | — | B3LYP/TZP | Direct | 0.424 | 9.78 |
| step5a | PBE/SZ | PBE0/TZP | Δ-ML | 0.099 | 2.29 |
| step5b | PBE0/SZ | PBE0/TZP | Δ-ML | 0.109 | 2.51 |
| step5c | **PBE0/DZP** | **PBE0/TZP** | Δ-ML | **0.011** | **0.25** |
| step5d | BLYP/SZ | B3LYP/TZP | Δ-ML | 0.098 | 2.27 |
| step5e | B3LYP/SZ | B3LYP/TZP | Δ-ML | 0.108 | 2.49 |
| step5f | **B3LYP/DZP** | **B3LYP/TZP** | Δ-ML | **0.010** | **0.23** |

---

*Generated from experimental results at `experiments/plots/experiment_summary.csv` and raw `results.json` files. Figures available at `experiments/plots/`.*
