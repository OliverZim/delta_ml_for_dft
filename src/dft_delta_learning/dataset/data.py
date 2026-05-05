"""Dataset loading and feature/label preparation utilities."""

from pathlib import Path

import numpy as np
import polars as pl
from ase import Atoms
from ase.db import connect

from dft_delta_learning.featurizers.molecules import (
    MoleculeFeaturizer,
)


def get_index_to_molecules_map(db_path: Path) -> dict[int, Atoms]:
    """Load molecules from an ASE database keyed by index.

    Args:
        db_path: Path to the ASE database.

    Returns:
        Mapping from molecule index to ``ase.Atoms``.
    """
    index_to_molecules = {}
    with connect(db_path) as db:  # type: ignore
        for row in db.select():
            index_to_molecules[row["index"]] = row.toatoms()
    return index_to_molecules


def get_index_to_features_map(
    db_path: Path,
    molecule_featurizer: MoleculeFeaturizer,
) -> dict[int, np.ndarray]:
    """Compute molecular features for all molecules in a database.

    Args:
        db_path: Path to the ASE database.
        molecule_featurizer: Featurizer implementing ``fit`` and ``transform``.

    Returns:
        Mapping from molecule index to feature vector.
    """
    index_to_molecules = get_index_to_molecules_map(db_path)
    molecule_featurizer.fit(list(index_to_molecules.values()))
    index_to_features = {
        idx: molecule_featurizer.transform([molecule])
        for idx, molecule in index_to_molecules.items()
    }
    return index_to_features


def prepare_dataset(
    molecules: Path,
    molecule_featurizer: MoleculeFeaturizer | None,
    labels: Path,
    target: str,
    baseline: str | None = None,
) -> pl.DataFrame:
    """Build the dataset with optional baseline and molecular features.

    Args:
        molecules: Path to the ASE database of molecules.
        molecule_featurizer: Optional featurizer for molecular descriptors.
        labels: Path to the labels parquet file.
        target: Column name for the target property.
        baseline: Optional column name for baseline values.

    Returns:
        Polars DataFrame containing indices, labels, optional baseline/delta,
        and optional molecular features.
    """
    dataset = pl.read_parquet(
        labels, columns=["index", target] + ([baseline] if baseline else [])
    )
    dataset = dataset.rename({target: "target"})
    if baseline:
        dataset = dataset.rename({baseline: "baseline"})
        dataset = dataset.with_columns(
            (pl.col("target") - pl.col("baseline")).alias("delta")
        )

    if molecule_featurizer is not None:
        index_to_features = get_index_to_features_map(molecules, molecule_featurizer)
        mol_features_df = pl.DataFrame(
            {
                "index": list(index_to_features.keys()),
                "mol_feature": list(index_to_features.values()),
            }
        )
        # explode the features into separate columns
        mol_features_df = mol_features_df.with_columns(
            pl.col("mol_feature").arr.to_struct(fields=lambda idx: f"{idx}")
        )
        mol_features_df = mol_features_df.unnest("mol_feature", separator="_")

        dataset = dataset.join(mol_features_df, on="index", how="inner")

    return dataset


def get_labels(data: pl.DataFrame, use_delta_ml: bool = False) -> pl.DataFrame:
    """Select target labels for training and evaluation.

    Args:
        data: Dataset with ``target`` and optional ``delta`` columns.
        use_delta_ml: Whether to return the ``delta`` column.

    Returns:
        Polars DataFrame containing the selected label column.
    """
    if use_delta_ml:
        return data.select(pl.col("delta"))
    else:
        return data.select(pl.col("target"))
