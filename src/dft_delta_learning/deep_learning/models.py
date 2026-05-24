"""Pydantic model configurations for deep learning models."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class SchNetConfig(BaseModel):
    """Configuration for the SchNet deep learning model."""

    name: Literal["schnet"] = "schnet"
    hidden_channels: int = Field(default=128, description="Hidden embedding dimension.")
    num_filters: int = Field(
        default=128, description="Number of filters in continuous-filter convolution."
    )
    num_interactions: int = Field(
        default=6, description="Number of interaction blocks."
    )
    num_gaussians: int = Field(
        default=50, description="Gaussian basis functions for distance expansion."
    )
    cutoff: float = Field(
        default=5.0, description="Cutoff distance for interactions (Angstrom)."
    )
    max_num_neighbors: int = Field(
        default=32, description="Maximum number of neighbors per atom."
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to concatenate baseline value as input feature.",
    )


class GCNConfig(BaseModel):
    """Configuration for the Graph Convolutional Network (GCN) model."""

    name: Literal["gcn"] = "gcn"
    input_dim: int = Field(
        default=8,
        description="Input feature dimension (8 for default RDKit atom features).",
    )
    hidden_channels: int = Field(default=128, description="Hidden embedding dimension.")
    num_layers: int = Field(default=3, description="Number of GCN layers.")
    dropout: float = Field(
        default=0.1, description="Dropout probability between layers."
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to concatenate baseline value as input feature.",
    )


class GINEConfig(BaseModel):
    """Configuration for GINE (Graph Isomorphism Network with Edge features)."""

    name: Literal["gine"] = "gine"
    input_dim: int = Field(
        default=8,
        description="Input feature dimension (8 for default RDKit atom features).",
    )
    hidden_channels: int = Field(default=128, description="Hidden embedding dimension.")
    num_layers: int = Field(default=3, description="Number of GINE layers.")
    dropout: float = Field(
        default=0.1, description="Dropout probability between layers."
    )
    edge_dim: int = Field(
        default=8,
        description="Edge feature dimension (8 for default RDKit bond features).",
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to concatenate baseline value as input feature.",
    )


DLModelConfig = Annotated[
    Union[SchNetConfig, GCNConfig, GINEConfig],
    Field(discriminator="name"),
]
