from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

ModelConfig = Annotated[
    Union["RidgeConfig", "KernelRidgeConfig"], Field(discriminator="name")
]


class RidgeConfig(BaseModel):
    """Configuration for the Ridge regression model."""

    name: Literal["ridge"] = "ridge"
    alpha: float = Field(default=1.0, description="Regularization strength.")


class KernelRidgeConfig(BaseModel):
    """Configuration for the Kernel Ridge regression model."""

    name: Literal["kernel_ridge"] = "kernel_ridge"
    alpha: float = Field(default=1.0, description="Regularization strength.")
    gamma: float = Field(description="Kernel coefficient for the laplacian kernel.")
