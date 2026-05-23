"""Pydantic model configurations for all supported regression models."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

ModelConfig = Annotated[
    Union[
        "RidgeConfig",
        "KernelRidgeConfig",
        "RidgeWithRBFSamplerConfig",
        "KernelRidgeWithNystromConfig",
    ],
    Field(discriminator="name"),
]


class RidgeConfig(BaseModel):
    """Configuration for the Ridge regression model."""

    name: Literal["ridge"] = "ridge"
    alpha: float = Field(default=1.0, description="Regularization strength.")


class KernelRidgeConfig(BaseModel):
    """Configuration for the exact Kernel Ridge regression model."""

    name: Literal["kernel_ridge"] = "kernel_ridge"
    alpha: float = Field(default=1.0, description="Regularization strength.")
    gamma: float = Field(description="Kernel coefficient for the laplacian kernel.")


class RidgeWithRBFSamplerConfig(BaseModel):
    """Configuration for Ridge regression with Random Fourier Features (RBFSampler)."""

    name: Literal["ridge_rbf_sampler"] = "ridge_rbf_sampler"
    alpha: float = Field(default=1.0, description="Regularization strength.")
    gamma: float = Field(description="Kernel width for RBFSampler (1/sigma).")
    n_components: int = Field(
        default=500, description="Number of random Fourier features."
    )


class KernelRidgeWithNystromConfig(BaseModel):
    """Configuration for Kernel Ridge regression with Nystroem approximation."""

    name: Literal["kernel_ridge_nystrom"] = "kernel_ridge_nystrom"
    alpha: float = Field(default=1.0, description="Regularization strength.")
    gamma: float = Field(description="Kernel width for Nystroem (1/sigma).")
    n_components: int = Field(
        default=1000, description="Number of inducing points (rank)."
    )
