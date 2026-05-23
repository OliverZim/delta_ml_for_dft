"""Standalone QM9 unsupervised analysis following Valdes (2023)."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from display_tree import display_tree  # type: ignore
from matplotlib import pyplot as plt
from pyod.models.cblof import CBLOF
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.loda import LODA
from pyod.models.lof import LOF
from pyod.models.suod import SUOD
from sklearn.preprocessing import StandardScaler

try:
    import skdim
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit("scikit-dimension is required") from exc

try:
    import umap
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit("umap-learn is required") from exc


QM9_PROPERTIES = [
    "A",
    "B",
    "C",
    "mu",
    "alpha",
    "homo",
    "lumo",
    "gap",
    "r2",
    "zpve",
    "u0",
    "u298",
    "h298",
    "g298",
    "cv",
    "u0_atom",
    "u298_atom",
    "h298_atom",
    "g298_atom",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QM9 unsupervised analysis based on Valdes (2023)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/qm9.csv"),
        help="Path to qm9.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/qm9_analysis"),
        help="Output directory for results.",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def load_qm9(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [col for col in QM9_PROPERTIES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing QM9 properties: {missing}")
    return df


def standardize_features(df: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(df[QM9_PROPERTIES])


def intrinsic_dimension_estimates(x: np.ndarray) -> pd.DataFrame:
    estimators = {
        "danco": skdim.id.DANCo,
        "corrint": skdim.id.CorrInt,
        "fisher_s": skdim.id.FisherS,
        "mle": skdim.id.MLE,
    }
    results = []
    for name, estimator_cls in estimators.items():
        try:
            estimator = estimator_cls()
            value = estimator.fit(x).dimension_
            results.append({"estimator": name, "idim": float(value)})
        except Exception as exc:  # pragma: no cover - estimator-specific failures
            results.append(
                {
                    "estimator": name,
                    "idim": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return pd.DataFrame(results)


def run_suod_outliers(
    x: np.ndarray, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    detectors = [
        CBLOF(),
        HBOS(),
        LODA(),
        LOF(),
        IForest(random_state=random_state),
    ]
    suod = SUOD(
        base_estimators=detectors,
        verbose=True,
        n_jobs=1,
    )
    suod.fit(x)
    scores = suod.decision_scores_
    q1, q3 = np.percentile(scores, [25, 75])
    iqr = q3 - q1
    threshold_upper = q3 + 1.5 * iqr
    threshold_lower = q1 - 1.5 * iqr
    labels = ((scores > threshold_upper) | (scores < threshold_lower)).astype(int)
    return scores, labels


def run_umap(x: np.ndarray, random_state: int) -> np.ndarray:
    reducer = umap.UMAP(random_state=random_state)
    return reducer.fit_transform(x)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_umap(embedding: np.ndarray, labels: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(8, 6))
    palette = {0: "#4c78a8", 1: "#e45756"}
    sns.scatterplot(
        x=embedding[:, 0],
        y=embedding[:, 1],
        hue=labels,
        palette=palette,
        s=6,
        linewidth=0,
    )
    plt.title("UMAP embedding with SUOD outliers")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.legend(title="Outlier", loc="best")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_umap_clusters(embedding: np.ndarray, clusters: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=embedding[:, 0],
        y=embedding[:, 1],
        hue=clusters,
        palette="tab20",
        s=6,
        linewidth=0,
        legend=False,
    )
    plt.title("UMAP embedding with Tree-SNE clusters")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_score_distribution(scores: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    sns.histplot(scores, bins=100, kde=True, color="#4c78a8")
    plt.title("SUOD outlier score distribution")
    plt.xlabel("Outlier score")
    plt.ylabel("Count")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading QM9 dataset...")
    df = load_qm9(args.input)

    # subsample the data for quick testing
    print("Subsampling data for analysis...")
    df_sampled = df
    print("Standardizing features...")
    features = StandardScaler().fit_transform(df_sampled[QM9_PROPERTIES])

    # # print("Estimating intrinsic dimensionality...")
    # # idim_df = intrinsic_dimension_estimates(x_sample)
    # # save_csv(idim_df, output_dir / "idim_estimates.csv")

    print("Running SUOD outlier detection...")
    scores, labels = run_suod_outliers(features, args.random_state)
    outlier_df = pd.DataFrame(
        {
            "mol_id": df_sampled["mol_id"],
            "outlier_score": scores,
            "outlier_label": labels,
        }
    )
    save_csv(outlier_df, output_dir / "outlier_scores.csv")

    print("Dimensionality reduction with UMAP...")
    umap_embedding = run_umap(features, args.random_state)
    umap_df = pd.DataFrame(
        {
            "mol_id": df_sampled["mol_id"],
            "umap_1": umap_embedding[:, 0],
            "umap_2": umap_embedding[:, 1],
            "outlier_label": labels,
        }
    )
    save_csv(umap_df, output_dir / "umap_coords.csv")

    plot_umap(umap_embedding, labels, output_dir / "umap_outliers.png")
    plot_score_distribution(scores, output_dir / "outlier_score_dist.png")

    print("Running Tree-SNE clustering on the data without outliers...")
    inlier_mask = labels == 0
    features_inliers = features[inlier_mask]
    tree_sne_class = getattr(importlib.import_module("tree_sne"), "TreeSNE")
    tree_sne = tree_sne_class(
        init_df=1,
        rand_state=args.random_state,
        map_dims=1,
        max_iter=1000,
        knn_algo="vp-tree",
        theta=0.5,
        perp=365,
        conservativeness=12,
    )
    embeddings, clusters, best_clusters = tree_sne._grow_tree(
        features_inliers, n_layers=50, get_clusters=True, bottom=0.01
    )

    print("Aggregating summary results...")

    n_samples = len(df_sampled)
    full_embeddings = np.full(
        (n_samples, embeddings.shape[1], embeddings.shape[2]),
        np.nan,
    )
    full_embeddings[inlier_mask] = embeddings
    embeddings_df = pd.DataFrame(
        full_embeddings.reshape(n_samples, -1),
        columns=[
            f"layer_{i + 1}_dim_{j + 1}"
            for i in range(embeddings.shape[1])
            for j in range(embeddings.shape[2])
        ],
    )

    embeddings_df.insert(0, "mol_id", df_sampled["mol_id"].to_numpy())
    save_csv(embeddings_df, output_dir / "tree_sne_embeddings.csv")

    full_clusters = np.full((clusters.shape[0], n_samples), -1, dtype=int)
    full_clusters[:, inlier_mask] = clusters
    best_clusters_full = np.full(n_samples, -1, dtype=int)
    best_clusters_full[inlier_mask] = best_clusters.astype(int)
    clusters_df = pd.DataFrame(
        full_clusters.T,
        columns=[f"cluster_layer_{i + 1}" for i in range(clusters.shape[0])],
    )
    clusters_df.insert(0, "mol_id", df_sampled["mol_id"].to_numpy())
    clusters_df.insert(1, "best_cluster", best_clusters_full)
    save_csv(clusters_df, output_dir / "tree_sne_clusters.csv")

    plot_umap_clusters(
        umap_embedding,
        best_clusters_full,
        output_dir / "umap_tree_sne_clusters.png",
    )

    print("Visualizing Tree-SNE tree...")
    tree_fig = display_tree(full_embeddings, true_labels=best_clusters_full)
    tree_fig.savefig(output_dir / "tree_sne_tree.png", dpi=300, bbox_inches="tight")
    plt.close(tree_fig)

    summary_df = pd.DataFrame(
        {
            "n_samples_total": [len(df)],
            "n_samples_analysis": [len(df_sampled)],
            "n_outliers": [int(labels.sum())],
            "outlier_ratio": [float(labels.mean())],
            "tree_sne_layers": [embeddings.shape[1]],
            "tree_sne_best_clusters": [int(np.unique(best_clusters).size)],
        }
    )
    save_csv(summary_df, output_dir / "summary.csv")


if __name__ == "__main__":
    main()
