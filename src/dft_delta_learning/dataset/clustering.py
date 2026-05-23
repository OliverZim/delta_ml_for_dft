"""Clustering routines for molecular diversity analysis using BitBirch."""

import builtins
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Union

import bblean
import bblean.analysis as analysis
import bblean.plotting as plotting
import bblean.similarity as iSIM
import numpy as np
import polars as pl
from PIL.PngImagePlugin import PngImageFile


class DataMock:
    """A mock object that intercepts being passed to f.write()."""

    def __init__(self, pil_img: PngImageFile) -> None:
        """Wrap a PIL image so it can be passed to f.write()."""
        self.pil_img: PngImageFile = pil_img


@contextmanager
def patch_rdkit_and_dir(target_path: Union[str, os.PathLike[str]]) -> Iterator[None]:
    """Temporarily changes directory and bypasses RDKit PIL .data AttributeError.

    Isolates environment variables cleanly with strict type annotations.
    """
    original_cwd: str = os.getcwd()
    os.makedirs(target_path, exist_ok=True)
    os.chdir(target_path)

    # Store reference to the real open function
    original_open = builtins.open

    class SmartFileWrapper:
        def __init__(self, filename: Union[str, int, bytes], mode: str) -> None:
            self.file_obj: Any = original_open(filename, mode)  # type: ignore[call-overload]

        def __enter__(self) -> "SmartFileWrapper":
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            self.file_obj.close()

        def write(self, data: Union[DataMock, bytes, str]) -> None:
            if isinstance(data, DataMock):
                data.pil_img.save(self.file_obj, format="PNG")
            else:
                self.file_obj.write(data)

    # Inject the temporary 'data' property into Pillow's image class
    # to stop the AttributeError from triggering on `img.data`
    setattr(PngImageFile, "data", property(lambda self: DataMock(self)))

    setattr(builtins, "open", SmartFileWrapper)
    try:
        yield
    finally:
        builtins.open = original_open
        if hasattr(PngImageFile, "data"):
            delattr(PngImageFile, "data")
        os.chdir(original_cwd)


def cluster(
    df: pl.DataFrame,
    target_dir: Path,
    n_fingerprint_bits: int = 2048,
    fingerprint_kind: str = "ecfp4",
    isim_multiplier: float = 1.0,
    branching_factor: int = 50,
) -> None:
    """Cluster molecules by structural similarity using BitBirch.

    Computes ECFP4 fingerprints, estimates an adaptive similarity threshold
    via iSIM statistics, runs BitBirch clustering, and saves the results
    (cluster assignments, summary plots, t-SNE visualization, and metadata).

    Args:
        df: DataFrame containing a ``smiles`` column.
        target_dir: Directory to write output files.
        n_fingerprint_bits: Number of bits for the Morgan fingerprint.
        fingerprint_kind: Fingerprint type passed to ``bblean`` (default ``ecfp4``).
        isim_multiplier: Scaling factor for the iSIM standard deviation when
            computing the adaptive clustering threshold.
        branching_factor: BitBirch branching factor.

    """
    smiles = df["smiles"].to_numpy()
    fps = bblean.fps_from_smiles(
        smiles, pack=True, n_features=n_fingerprint_bits, kind=fingerprint_kind
    )

    # Estimate an adaptive similarity threshold from iSIM statistics.
    # threshold = mean_similarity + k * std_deviation controls cluster granularity.
    average_sim = iSIM.jt_isim(fps)
    isim_sigma = iSIM.estimate_jt_std(fps)
    threshold = average_sim + isim_multiplier * isim_sigma
    print(
        f"Average similarity: {average_sim:.4f}, Similarity std: {isim_sigma:.4f}, \
        Threshold: {threshold:.4f}"
    )

    print("Clustering with BitBirch...")
    bb_tree = bblean.BitBirch(
        branching_factor=branching_factor,
        threshold=threshold,
        merge_criterion="diameter",
    )
    bb_tree.fit(fps)

    clusters = bb_tree.get_cluster_mol_ids()
    bb_tree.recluster_inplace(
        iterations=10, extra_threshold=isim_sigma, shuffle=False, verbose=False
    )
    clusters = bb_tree.get_cluster_mol_ids()

    # analyze the clustering
    ca = analysis.cluster_analysis(clusters, fps, smiles)

    # Afterwards we can use the utility functions on the bblean.plotting module
    fig_summary_plot, _ = plotting.summary_plot(ca, title="QM9")

    print("Plotting cluster samples...")
    with patch_rdkit_and_dir(target_dir / "cluster_images"):
        for cluster_idx, _ in enumerate(clusters):
            plotting.dump_mol_images(
                smiles, clusters, cluster_idx=cluster_idx, batch_size=10
            )

    print("Plotting t-SNE...")
    fig_tsne, _ = plotting.tsne_plot(ca, title="QM9", perplexity=50)

    print(f"Saving results to {target_dir}...")
    cluster_ids = np.zeros(len(smiles), dtype=int)
    for cluster_id, cluster in enumerate(clusters):
        cluster_ids[cluster] = cluster_id
    df_clusters = pl.DataFrame({"smiles": smiles, "cluster_id": cluster_ids})

    metadata = {
        "n_fingerprint_bits": n_fingerprint_bits,
        "fingerprint_kind": fingerprint_kind,
        "isim_multiplier": isim_multiplier,
        "branching_factor": branching_factor,
        "average_similarity": average_sim,
        "similarity_std": isim_sigma,
        "threshold": threshold,
    }

    df_clusters.write_parquet(target_dir / "clusters.parquet")
    fig_summary_plot.savefig(target_dir / "clusters_summary_plot.png")
    fig_tsne.savefig(target_dir / "clusters_tsne_plot.png")
    json.dump(metadata, open(target_dir / "clustering_metadata.json", "w"), indent=4)
