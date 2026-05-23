This implementation plan follows the methodology established in **"Valdés and Tchagang - 2023 - Understanding the Structure of QM7b and QM9 Quantum Mechanical Datasets Using Unsupervised Learning.pdf"** to characterize the structural complexity of the QM9 dataset[cite: 1].

---

## **Phase 1: Preprocessing and Dimensionality Estimation**
The goal is to eliminate scale bias and understand the true dimensionality of the 19 quantum mechanical properties of QM9[cite: 1].

### **1.1. Detailed Implementation**
*   **Standardization**: Convert the 19 electronic properties into z-scores, resulting in a mean of zero and unit variance for all features[cite: 1].
    *   *Library*: `scikit-learn` (`StandardScaler`).
*   **Intrinsic Dimension (IDim) Analysis**: Apply a consensus of estimators to determine the dimension of the embedded manifold[cite: 1].
    *   *Library*: `scikit-dimension`[cite: 1].
    *   *Specific Estimators*: Use DANCO, Correlation Integral, Fisher separability, and Maximum Likelihood (MLE)[cite: 1].

### **1.2. Expected Results**
*   The IDim for QM9 is expected to fall within the range of **3.07 to 9.00**[cite: 1].
*   Most information should be contained in a subspace approximately **25%** the size of the original descriptor space[cite: 1].

---

## **Phase 2: Outlier Identification (SUOD Framework)**
The plan utilizes a heterogeneous ensemble approach to identify anomalous molecules that deviate from the general distribution[cite: 1].

### **2.1. Detailed Implementation**
*   **SUOD Ensemble**: Implement the Scalable Unsupervised Outlier Detection (SUOD) framework[cite: 1].
    *   *Library*: `PyOD` (incorporating the SUOD module)[cite: 1].
*   **Base Models**: Combine the following state-of-the-art techniques[cite: 1]:
    1.  **CBLOF**: Cluster-based Local Outlier Factor[cite: 1].
    2.  **HBOS**: Histogram-based Outlier Score[cite: 1].
    3.  **LODA**: Lightweight On-line Detector of Anomalies[cite: 1].
    4.  **LOF**: Local Outlier Factor[cite: 1].
    5.  **Isolation Forest**[cite: 1].
*   **Classification Strategy**:
    *   Calculate a combined SUOD outlier score[cite: 1].
    *   Set the classification threshold using the **1.5 * Interquartile Range (IQR)** rule on the scores[cite: 1].

### **2.2. Expected Results**
*   Approximately **4.8%** of the QM9 dataset (roughly 6,430 molecules) will be identified as outliers[cite: 1].
*   Outlier scores will show a **U-shaped dependency** on molecule size; molecules with very few ($<11$) or very many ($>25$) atoms are most likely to be outliers[cite: 1].

---

## **Phase 3: Hierarchical Clustering (Tree-SNE)**
Traditional hierarchical clustering is prohibitive for 134k molecules; therefore, a stacked t-SNE approach is used[cite: 1].

### **3.1. Detailed Implementation**
*   **Stacking Embeddings**: Generate 100 layers of one-dimensional t-SNE embeddings[cite: 1].
*   **Parameter Annealing**: Progressively decrease the **perplexity** (starting from ~365 down to ~1.06) and the **degrees of freedom** of the t-distribution across layers[cite: 1].
    *   *Library*: `tree-sne` (utilizing a Fourier transform-based fast t-SNE algorithm)[cite: 1].
*   **Alpha-Clustering**: Identify stable cluster assignments by finding levels where clustering remains consistent across the largest range of alpha values[cite: 1].

### **3.2. Expected Results**
*   The analysis should reveal **33 stable clusters** within the QM9 core, typically identified between alpha-levels 13 and 20[cite: 1].
*   The core region will consist of densely packed "inliner" objects in a profusely clustered pattern[cite: 1].

---

## **Phase 4: Manifold Mapping and Visualization**
The final step integrates the clustering and outlier data into a visual 2D space[cite: 1].

### **4.1. Detailed Implementation**
*   **Nonlinear Mapping**: Apply the **UMAP** algorithm to reduce the 19 properties to 2D coordinates[cite: 1].
    *   *Library*: `umap-learn`[cite: 1].
*   **Overlay Analysis**: Overlap the SUOD outlier/inliner labels and the tree-SNE cluster IDs onto the UMAP plot[cite: 1].

### **4.2. Expected Results**
*   The visualization will show a **ring-shaped cloud** of scattered outliers surrounding a smaller, densely clustered core[cite: 1].
*   Spatial locations in the manifold will correlate strongly with the number of atoms per molecule ($N_{atoms}$), allowing for predictive modeling of molecular composition from location[cite: 1].
