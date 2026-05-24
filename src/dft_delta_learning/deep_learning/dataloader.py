"""Data loading utilities for graph-based and geometry-based deep learning models.

Converts molecular data (SMILES or ASE Atoms) into PyTorch Geometric ``Data``
objects suitable for GCN, GINE, and SchNet models.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import rdchem
from torch_geometric.data import Data
from tqdm import tqdm

ATOM_FEATURE_DIM = 8
EDGE_FEATURE_DIM = 8


# ---------------------------------------------------------------------------
# Atom and bond feature extraction
# ---------------------------------------------------------------------------


def atom_features(atom: Chem.Atom) -> list[float]:
    """Compute an 8-dimensional feature vector for an RDKit atom.

    Features: atomic number/10, degree/4, formal charge, number of H/4,
    aromaticity flag, and three one-hot hybridization flags (SP, SP2, SP3).

    Args:
        atom: An RDKit atom.

    Returns:
        List of 8 floating-point features.

    """
    hybridization = atom.GetHybridization()
    return [
        atom.GetAtomicNum() / 10.0,
        atom.GetTotalDegree() / 4.0,
        float(atom.GetFormalCharge()),
        atom.GetTotalNumHs() / 4.0,
        float(atom.GetIsAromatic()),
        float(hybridization == rdchem.HybridizationType.SP),
        float(hybridization == rdchem.HybridizationType.SP2),
        float(hybridization == rdchem.HybridizationType.SP3),
    ]


def bond_features(bond: Chem.Bond) -> list[float]:
    """Compute an 8-dimensional feature vector for an RDKit bond.

    Features: four one-hot bond-type flags (SINGLE, DOUBLE, TRIPLE, AROMATIC),
    conjugation flag, in-ring flag, and two stereo flags (STEREOE, STEREOZ).

    Args:
        bond: An RDKit bond.

    Returns:
        List of 8 floating-point features.

    """
    bond_type = bond.GetBondType()
    stereo = bond.GetStereo()
    return [
        float(bond_type == rdchem.BondType.SINGLE),
        float(bond_type == rdchem.BondType.DOUBLE),
        float(bond_type == rdchem.BondType.TRIPLE),
        float(bond_type == rdchem.BondType.AROMATIC),
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
        float(stereo == rdchem.BondStereo.STEREOE),
        float(stereo == rdchem.BondStereo.STEREOZ),
    ]


# ---------------------------------------------------------------------------
# SMILES → graph conversion
# ---------------------------------------------------------------------------


def smiles_to_graph(
    smiles: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a SMILES string into graph tensors for a GNN.

    The graph includes undirected edges (both directions for every bond).

    Args:
        smiles: A SMILES string.

    Returns:
        A tuple ``(x, edge_index, edge_attr)`` where:

        - ``x``: Node feature matrix of shape ``(N, 8)``.
        - ``edge_index``: Edge indices of shape ``(2, E)``.
        - ``edge_attr``: Edge feature matrix of shape ``(E, 8)``.

    Raises:
        ValueError: If the SMILES string cannot be parsed by RDKit.

    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: '{smiles}'")

    # Node features -----------------------------------------------------------
    x = torch.tensor(
        [atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32
    )

    # Edge features -----------------------------------------------------------
    edge_indices: list[list[int]] = []
    edge_attrs: list[list[float]] = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edge_indices.append([i, j])
        edge_indices.append([j, i])  # undirected
        edge_attrs.append(bf)
        edge_attrs.append(bf)

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        # Single-atom molecule: empty edge tensors with correct shapes.
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32)

    return x, edge_index, edge_attr


# ---------------------------------------------------------------------------
# ASE Atoms → SchNet Data conversion
# ---------------------------------------------------------------------------


def atoms_to_schnet_data(atoms: Atoms, target: float) -> Data:
    """Convert an ASE ``Atoms`` object into a PyG ``Data`` object for SchNet.

    Args:
        atoms: An ASE ``Atoms`` instance with 3-D positions.
        target: The scalar regression target (e.g. atomisation energy).

    Returns:
        A ``Data`` object with attributes ``z`` (atomic numbers, long),
        ``pos`` (coordinates, float32), and ``y`` (target, float32).

    """
    atomic_numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions()

    data = Data(
        z=torch.tensor(atomic_numbers, dtype=torch.long),
        pos=torch.tensor(positions, dtype=torch.float32),
        y=torch.tensor([target], dtype=torch.float32),
    )

    return data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _atoms_to_smiles(atoms: Atoms) -> str:
    """Convert an ASE ``Atoms`` object to a SMILES string via XYZ block.

    Args:
        atoms: ASE ``Atoms`` instance.

    Returns:
        SMILES string.

    Raises:
        ValueError: If the molecule cannot be parsed by RDKit.

    """
    n_atoms = len(atoms)
    lines = [f"{n_atoms}", ""]
    for atom in atoms:
        symbol = atom.symbol
        x, y, z = atom.position
        lines.append(f"{symbol} {x:.8f} {y:.8f} {z:.8f}")
    xyz_block = "\n".join(lines)

    mol = Chem.MolFromXYZBlock(xyz_block)
    if mol is None:
        raise ValueError(
            f"Failed to convert ASE Atoms to RDKit Mol: {atoms.get_chemical_formula()}"
        )
    return Chem.MolToSmiles(mol)


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------


def build_graph_dataset(
    df: pd.DataFrame,
    indices: Sequence[int],
    target_array: np.ndarray,
    baseline_array: Optional[np.ndarray] = None,
    baseline_col: str | None = None,
) -> list[Data]:
    """Build a list of PyG ``Data`` objects for graph-based models (GCN/GINE).

    Each entry contains node features, edge indices, edge attributes, the
    (normalized) target, and optional baseline / reference energies.

    Args:
        df: DataFrame with molecule information. Must contain a ``"smiles"``
            column, or a ``"molecule"`` column of ASE ``Atoms`` from which
            SMILES can be derived.
        indices: Row indices into ``df`` for the desired subset.
        target_array: Array of regression targets (can be delta or direct).
        baseline_array: Optional array of baseline energy values.
        baseline_col: Optional column name in ``df`` for the baseline value.
            When provided, the baseline value is added as ``y_baseline``
            on each ``Data`` object for use as a model input feature.

    Returns:
        List of ``Data`` objects.

    """
    # Resolve SMILES ----------------------------------------------------------
    if "smiles" in df.columns:
        smiles_list = df["smiles"].values
    elif "molecule" in df.columns:
        smiles_list = [_atoms_to_smiles(mol) for mol in df["molecule"].values]
    else:
        raise KeyError(
            "DataFrame must contain either a 'smiles' column or a 'molecule' "
            "column with ASE Atoms objects."
        )

    data_list: list[Data] = []

    for idx in tqdm(indices, desc="Building graph dataset"):
        smiles = smiles_list[idx]
        x, edge_index, edge_attr = smiles_to_graph(smiles)
        y_val = target_array[idx]

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor([float(y_val)], dtype=torch.float32),
        )

        if baseline_array is not None:
            base_val = float(baseline_array[idx])
            data.baseline_energy = torch.tensor([base_val], dtype=torch.float32)
            # Reference energy = original high-level property before delta
            data.reference_energy = torch.tensor(
                [float(y_val) + base_val], dtype=torch.float32
            )
        else:
            data.reference_energy = torch.tensor([float(y_val)], dtype=torch.float32)

        if baseline_col is not None:
            baseline_val = df.iloc[idx][baseline_col]
            data.y_baseline = torch.tensor([baseline_val], dtype=torch.float)

        data_list.append(data)

    return data_list


def build_schnet_dataset(
    df: pd.DataFrame,
    indices: Sequence[int],
    target_array: np.ndarray,
    baseline_array: Optional[np.ndarray] = None,
    baseline_col: str | None = None,
) -> list[Data]:
    """Build a list of PyG ``Data`` objects for the SchNet model.

    Each entry contains atomic numbers, 3-D positions, the (normalized) target,
    and optional baseline / reference energies.

    Args:
        df: DataFrame with an ``"molecule"`` column of ASE ``Atoms``.
        indices: Row indices into ``df`` for the desired subset.
        target_array: Array of regression targets (can be delta or direct).
        baseline_array: Optional array of baseline energy values.
        baseline_col: Optional column name in ``df`` for the baseline value.
            When provided, the baseline value is added as ``y_baseline``
            on each ``Data`` object for use as a model input feature.

    Returns:
        List of ``Data`` objects.

    """
    if "molecule" not in df.columns:
        raise KeyError(
            "DataFrame must contain a 'molecule' column with ASE Atoms objects."
        )

    molecules = df["molecule"].values
    data_list: list[Data] = []

    for idx in tqdm(indices, desc="Building SchNet dataset"):
        atoms = molecules[idx]
        y_val = target_array[idx]
        data = atoms_to_schnet_data(atoms, float(y_val))

        if baseline_array is not None:
            base_val = float(baseline_array[idx])
            data.baseline_energy = torch.tensor([base_val], dtype=torch.float32)
            data.reference_energy = torch.tensor(
                [float(y_val) + base_val], dtype=torch.float32
            )
        else:
            data.reference_energy = torch.tensor([float(y_val)], dtype=torch.float32)

        if baseline_col is not None:
            baseline_val = df.iloc[idx][baseline_col]
            data.y_baseline = torch.tensor([baseline_val], dtype=torch.float)

        data_list.append(data)

    return data_list
