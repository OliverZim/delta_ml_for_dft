"""Molecular featurizers used for learning tasks."""

from typing import Annotated, Literal, Protocol, Union

import numpy as np
from ase import Atoms
from dscribe.descriptors import CoulombMatrix
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin

MoleculeFeaturizerConfig = Annotated[
    Union["CoulombEigenvalueConfig", "SortedCoulombMatrixConfig"],
    Field(discriminator="name"),
]


class MoleculeFeaturizer(Protocol):
    """Protocol for molecule featurizers. These are used to convert the raw
    molecule data to molecular descriptors. Important: While the featurizer can
    be applied to a batch of molecules, the transformation has to be indepentend
    of the batch (i.e. it should not compute any statistics on the batch) and
    applicable on a per-element basis."""

    def fit(
        self,
        x: list[Atoms],
        y: np.ndarray | None = None,
    ) -> "MoleculeFeaturizer": ...

    def transform(self, x: list[Atoms]) -> np.ndarray: ...


class CoulombEigenvalueConfig(BaseModel):
    """Configuration for the Coulomb eigenvalue featurizer."""

    name: Literal["coulomb_eigenvalues"] = "coulomb_eigenvalues"
    n_atoms_max: int = Field(default=29, description="Max atoms.")


class CoulombEigenvalueFeaturizer(BaseEstimator, TransformerMixin):
    """Sklearn-style featurizer using DScribe Coulomb eigenvalue spectrum."""

    def __init__(self, n_atoms_max: int, dtype: str = "float32") -> None:
        """Initialize the featurizer.

        Args:
            n_atoms_max: Maximum number of atoms expected in a molecule.
            dtype: NumPy dtype for returned feature arrays.
        """
        self.n_atoms_max = n_atoms_max
        self.dtype = np.dtype(dtype)

    def fit(
        self,
        x: list[Atoms],
        y: np.ndarray | None = None,
    ) -> "CoulombEigenvalueFeaturizer":
        """No-op fit to comply with the sklearn transformer API.

        Args:
            x: List of ``ase.Atoms`` instances.
            y: Optional target values.

        Returns:
            Self.
        """
        return self

    def transform(self, x: list[Atoms]) -> np.ndarray:
        """Compute Coulomb eigenvalue features for a batch of molecules.

        Args:
            x: List of ``ase.Atoms`` instances.

        Returns:
            Array of Coulomb eigenvalue features.

        Raises:
            ValueError: If any molecule exceeds ``n_atoms_max``.
        """
        largest_system = max(len(atoms) for atoms in x)
        if largest_system > self.n_atoms_max:
            raise ValueError(
                "n_atoms_max is too small for the provided batch: "
                f"largest system has {largest_system} atoms, "
                f"but n_atoms_max={self.n_atoms_max}."
            )

        descriptor = CoulombMatrix(
            n_atoms_max=self.n_atoms_max,
            permutation="eigenspectrum",
            sparse=False,
        )
        features = descriptor.create(x, n_jobs=-1)
        return np.asarray(features, dtype=self.dtype)


class SortedCoulombMatrixConfig(BaseModel):
    """Configuration for the sorted Coulomb matrix featurizer."""

    name: Literal["sorted_coulomb_matrix"] = "sorted_coulomb_matrix"
    n_atoms_max: int = Field(default=29, description="Max atoms.")


class SortedCoulombMatrixFeaturizer(BaseEstimator, TransformerMixin):
    """Sklearn-style featurizer using DScribe sorted Coulomb matrix."""

    def __init__(self, n_atoms_max: int, dtype: str = "float32") -> None:
        """Initialize the featurizer.

        Args:
            n_atoms_max: Maximum number of atoms expected in a molecule.
            dtype: NumPy dtype for returned feature arrays.
        """
        self.n_atoms_max = n_atoms_max
        self.dtype = np.dtype(dtype)

    def fit(
        self,
        x: list[Atoms],
        y: np.ndarray | None = None,
    ) -> "SortedCoulombMatrixFeaturizer":
        """No-op fit to comply with the sklearn transformer API.

        Args:
            x: List of ``ase.Atoms`` instances.
            y: Optional target values.

        Returns:
            Self.
        """
        return self

    def transform(self, x: list[Atoms]) -> np.ndarray:
        """Compute sorted Coulomb matrix features for a batch of molecules.

        Args:
            x: List of ``ase.Atoms`` instances.

        Returns:
            Array of sorted Coulomb matrix features.

        Raises:
            ValueError: If any molecule exceeds ``n_atoms_max``.
        """
        largest_system = max(len(atoms) for atoms in x)
        if largest_system > self.n_atoms_max:
            raise ValueError(
                "n_atoms_max is too small for the provided batch: "
                f"largest system has {largest_system} atoms, "
                f"but n_atoms_max={self.n_atoms_max}."
            )

        descriptor = CoulombMatrix(
            n_atoms_max=self.n_atoms_max,
            permutation="sorted_l2",
            sparse=False,
        )
        features = descriptor.create(x, n_jobs=-1)
        return np.asarray(features, dtype=self.dtype)
