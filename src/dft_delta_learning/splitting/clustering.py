"""Clustering utilities for molecular scaffold-based splitting."""

import bblean
import bblean.analysis as analysis
import bblean.plotting as plotting
import numpy as np
from numpy.typing import NDArray


def cluster_with_bitbirch(smiles: NDArray[np.str_]) -> None:
    """Cluster SMILES strings using BitBirch on ECFP4 fingerprints.

    A lightweight standalone clustering routine that prints a summary plot.

    Args:
        smiles: Array of SMILES strings.

    """
    fingerprints = bblean.fps_from_smiles(
        smiles, pack=True, n_features=2048, kind="ecfp4"
    )  # ecfp4 corresponds to morgan fingerprints with radius 2
    bb_tree = bblean.BitBirch(
        branching_factor=50, threshold=0.3, merge_criterion="diameter"
    )
    bb_tree.fit(fingerprints)
    clusters = bb_tree.get_cluster_mol_ids()
    ca = analysis.cluster_analysis(clusters)
    plotting.summary_plot(ca, title="Diameter")
