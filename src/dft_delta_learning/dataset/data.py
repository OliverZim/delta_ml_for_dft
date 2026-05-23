"""Dataset loading and feature/label preparation utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from ase import Atoms
from ase.db import connect


def get_index_to_molecules_map(db_path: Path) -> dict[int, Atoms]:
    """Load molecules from an ASE database keyed by index.

    Args:
        db_path: Path to the ASE database.

    Returns:
        Mapping from molecule index to ``ase.Atoms``.

    """
    index_to_molecules = {}
    with connect(db_path) as db:
        for row in db.select():
            index_to_molecules[row["index"]] = row.toatoms()
    return index_to_molecules


def prepare_dataset(
    molecules: Path,
    labels: Path,
    clusters: Path,
    target: str,
    baseline: str | None = None,
) -> pd.DataFrame:
    """Build the dataset with raw molecules, labels, and clusters.

    Args:
        molecules: Path to the ASE database of molecules.
        labels: Path to the labels parquet file.
        clusters: Path to the clusters parquet file.
        target: Column name for the target property.
        baseline: Optional column name for baseline values.

    Returns:
        Pandas DataFrame containing molecules, labels, and clusters.

    """
    dataset = pl.read_parquet(
        labels,
        columns=["index", "smiles", target] + ([baseline] if baseline else []),
    )
    dataset = dataset.rename({target: "target"})
    if baseline:
        dataset = dataset.rename({baseline: "baseline"})
        dataset = dataset.with_columns(
            (pl.col("target") - pl.col("baseline")).alias("delta")
        )

    index_to_molecules = get_index_to_molecules_map(molecules)
    molecules_df = pd.DataFrame(
        {
            "index": list(index_to_molecules.keys()),
            "molecule": list(index_to_molecules.values()),
        }
    )
    dataset_pd = dataset.to_pandas()
    dataset_pd = dataset_pd.merge(molecules_df, on="index", how="inner")
    clusters_pd = pl.read_parquet(
        clusters, columns=["smiles", "cluster_id"]
    ).to_pandas()
    dataset_pd = dataset_pd.merge(clusters_pd, on="smiles", how="inner")
    dataset_pd.drop(columns=["index", "smiles"], inplace=True)
    return dataset_pd


def get_labels(data: pd.DataFrame, use_delta_ml: bool = False) -> np.ndarray:
    """Select target labels for training and evaluation.

    Args:
        data: Dataset with ``target`` and optional ``delta`` columns.
        use_delta_ml: Whether to return the ``delta`` column.

    Returns:
        Numpy array containing the selected label column.

    """
    if use_delta_ml:
        return data["delta"].to_numpy()
    return data["target"].to_numpy()
