"""Molecular featurizers used for learning tasks."""

from typing import Annotated, Any, Literal, Protocol, Union

import numpy as np
import pandas as pd
from dscribe.descriptors import SOAP, CoulombMatrix
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin

from dft_delta_learning.utils import get_available_cores

MoleculeFeaturizerConfig = Annotated[
    Union[
        "CoulombEigenvalueConfig",
        "SortedCoulombMatrixConfig",
        "SOAPConfig",
    ],
    Field(discriminator="name"),
]


class MoleculeFeaturizer(Protocol):
    """Protocol for molecule featurizers."""

    def fit(self, X: pd.DataFrame, y: Any | None = None) -> "MoleculeFeaturizer":
        """Validate input and return self."""
        ...

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute features for the given molecules."""
        ...

    def fit_transform(self, X: pd.DataFrame, y: Any | None = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        ...


class CoulombEigenvalueConfig(BaseModel):
    """Configuration for the Coulomb eigenvalue featurizer."""

    name: Literal["coulomb_eigenvalues"] = "coulomb_eigenvalues"
    n_atoms_max: int = Field(default=29, description="Max atoms.")


class CoulombEigenvalueFeaturizer(BaseEstimator, TransformerMixin):
    """Sklearn-style featurizer using DScribe Coulomb eigenvalue spectrum."""

    def __init__(self, n_atoms_max: int, dtype: str = "float32") -> None:
        """Initialize the featurizer.

        Args:
            n_atoms_max: Maximum number of atoms to pad/truncate to.
            dtype: NumPy dtype for the output features.

        """
        self.n_atoms_max = n_atoms_max
        self.dtype = np.dtype(dtype)

    def fit(
        self, X: pd.DataFrame, y: Any | None = None
    ) -> "CoulombEigenvalueFeaturizer":
        """Validate that the input contains a ``molecule`` column.

        Args:
            X: DataFrame with a ``molecule`` column of ``ase.Atoms`` objects.
            y: Ignored; present for sklearn API compatibility.

        Returns:
            The fitted featurizer.

        """
        if "molecule" not in X.columns:
            raise ValueError("Expected 'molecule' column in input DataFrame.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the Coulomb matrix eigenspectrum for each molecule.

        Args:
            X: DataFrame with a ``molecule`` column.

        Returns:
            DataFrame with original non-molecule columns plus eigenvalue features.

        """
        molecules = X["molecule"].tolist()
        largest_system = max(len(atoms) for atoms in molecules)
        if largest_system > self.n_atoms_max:
            raise ValueError(
                "n_atoms_max is too small for the provided batch: "
                f"largest system has {largest_system} atoms, "
                f"but n_atoms_max={self.n_atoms_max}."
            )

        X = X.drop(columns="molecule", errors="ignore")

        descriptor = CoulombMatrix(
            n_atoms_max=self.n_atoms_max,
            permutation="eigenspectrum",
            sparse=False,
        )
        features = descriptor.create(molecules, n_jobs=get_available_cores())
        features = np.asarray(features, dtype=self.dtype)
        feature_df = pd.DataFrame(
            features,
            columns=[f"Feature_{i}" for i in range(features.shape[1])],
        )
        return pd.concat([X.reset_index(drop=True), feature_df], axis=1)


class SOAPConfig(BaseModel):
    """Configuration for the SOAP (Smooth Overlap of Atomic Orbitals) featurizer."""

    name: Literal["soap"] = "soap"
    species: list[str] = Field(
        default=["H", "C", "N", "O", "F"],
        description="Chemical species to include (element symbols).",
    )
    r_cut: float = Field(default=6.0, description="Cutoff radius in Angstroms.")
    n_max: int = Field(
        default=8, description="Maximum number of radial basis functions."
    )
    l_max: int = Field(default=8, description="Maximum degree of spherical harmonics.")


class SOAPFeaturizer(BaseEstimator, TransformerMixin):
    """Sklearn-style featurizer using DScribe SOAP descriptor."""

    def __init__(
        self,
        species: list[str],
        r_cut: float = 6.0,
        n_max: int = 8,
        l_max: int = 8,
        dtype: str = "float32",
    ) -> None:
        """Initialize the SOAP featurizer.

        Args:
            species: List of element symbols (e.g., ["H", "C", "N", "O", "F"]).
            r_cut: Cutoff radius in Angstroms.
            n_max: Maximum number of radial basis functions.
            l_max: Maximum degree of spherical harmonics.
            dtype: NumPy dtype for the output features.
        """
        self.species = species
        self.r_cut = r_cut
        self.n_max = n_max
        self.l_max = l_max
        self.dtype = np.dtype(dtype)

    def fit(self, X: pd.DataFrame, y: Any | None = None) -> "SOAPFeaturizer":
        """Validate that the input contains a ``molecule`` column.

        Args:
            X: DataFrame with a ``molecule`` column of ``ase.Atoms`` objects.
            y: Ignored; present for sklearn API compatibility.

        Returns:
            The fitted featurizer.
        """
        if "molecule" not in X.columns:
            raise ValueError("Expected 'molecule' column in input DataFrame.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the SOAP power spectrum for each molecule.

        Args:
            X: DataFrame with a ``molecule`` column.

        Returns:
            DataFrame with original non-molecule columns plus SOAP features.
        """
        molecules = X["molecule"].tolist()

        X = X.drop(columns="molecule", errors="ignore")

        descriptor = SOAP(
            species=self.species,
            r_cut=self.r_cut,
            n_max=self.n_max,
            l_max=self.l_max,
            periodic=False,
            sparse=False,
            average="outer",
        )
        features = descriptor.create(molecules, n_jobs=get_available_cores())
        features = np.asarray(features, dtype=self.dtype)
        feature_df = pd.DataFrame(
            features,
            columns=[f"SOAP_{i}" for i in range(features.shape[1])],
        )
        return pd.concat([X.reset_index(drop=True), feature_df], axis=1)


class SortedCoulombMatrixConfig(BaseModel):
    """Configuration for the sorted Coulomb matrix featurizer."""

    name: Literal["sorted_coulomb_matrix"] = "sorted_coulomb_matrix"
    n_atoms_max: int = Field(default=29, description="Max atoms.")


class SortedCoulombMatrixFeaturizer(BaseEstimator, TransformerMixin):
    """Sklearn-style featurizer using DScribe sorted Coulomb matrix."""

    def __init__(self, n_atoms_max: int, dtype: str = "float32") -> None:
        """Initialize the featurizer.

        Args:
            n_atoms_max: Maximum number of atoms to pad/truncate to.
            dtype: NumPy dtype for the output features.

        """
        self.n_atoms_max = n_atoms_max
        self.dtype = np.dtype(dtype)

    def fit(
        self, X: pd.DataFrame, y: Any | None = None
    ) -> "SortedCoulombMatrixFeaturizer":
        """Validate that the input contains a ``molecule`` column.

        Args:
            X: DataFrame with a ``molecule`` column of ``ase.Atoms`` objects.
            y: Ignored; present for sklearn API compatibility.

        Returns:
            The fitted featurizer.

        """
        if "molecule" not in X.columns:
            raise ValueError("Expected 'molecule' column in input DataFrame.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the sorted Coulomb matrix for each molecule.

        Args:
            X: DataFrame with a ``molecule`` column.

        Returns:
            DataFrame with original non-molecule columns plus flattened
            Coulomb matrix features.

        """
        molecules = X["molecule"].tolist()
        largest_system = max(len(atoms) for atoms in molecules)
        if largest_system > self.n_atoms_max:
            raise ValueError(
                "n_atoms_max is too small for the provided batch: "
                f"largest system has {largest_system} atoms, "
                f"but n_atoms_max={self.n_atoms_max}."
            )

        X = X.drop(columns="molecule", errors="ignore")

        descriptor = CoulombMatrix(
            n_atoms_max=self.n_atoms_max,
            permutation="sorted_l2",
            sparse=False,
        )
        features = descriptor.create(molecules, n_jobs=get_available_cores())
        features = np.asarray(features, dtype=self.dtype)
        feature_df = pd.DataFrame(
            features,
            columns=[f"Feature_{i}" for i in range(features.shape[1])],
        )
        return pd.concat([X.reset_index(drop=True), feature_df], axis=1)
