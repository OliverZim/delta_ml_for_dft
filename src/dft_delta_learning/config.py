"""Configuration models and settings sources for experiments."""

from pathlib import Path
from typing import Any, Optional, Tuple, Type

from pydantic import Field, model_validator
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from dft_delta_learning.classical_ml.featurizers.molecules import (
    CoulombEigenvalueConfig,
    MoleculeFeaturizerConfig,
    SOAPConfig,  # noqa: F401
    SortedCoulombMatrixConfig,  # noqa: F401
)
from dft_delta_learning.classical_ml.models import (
    KernelRidgeConfig,  # noqa: F401
    KernelRidgeWithNystromConfig,  # noqa: F401
    ModelConfig,
    RidgeConfig,
    RidgeWithRBFSamplerConfig,  # noqa: F401
)
from dft_delta_learning.deep_learning.models import DLModelConfig


class JsonFromCliSource(JsonConfigSettingsSource):
    """Load settings from a JSON file path provided via CLI or init data."""

    def __call__(self) -> dict[str, Any]:
        """Load settings from a JSON config file if one was provided.

        Checks the CLI source first, then falls back to init data.

        Returns:
            Dictionary of settings loaded from the JSON file, or an empty
            dict if no config file path was provided.

        """
        cli_data = self.settings_sources_data.get("CliSettingsSource", {})
        json_file_path = cli_data.get("config_file_path")

        if not json_file_path:
            init_data = self.settings_sources_data.get("InitSettingsSource", {})
            json_file_path = init_data.get("config_file_path")

        if json_file_path:
            return self._read_file(Path(json_file_path))

        return {}


class DataSettings(BaseSettings):
    """Dataset configuration for molecules and label sources."""

    molecules: Path = Field(
        default=Path("data/molecules.db"),
        description="Path to the molecule database.",
    )
    labels: Path = Field(
        default=Path("data/atomization.parquet"),
        description="Path to the labels parquet file.",
    )
    clusters: Path = Field(
        default=Path("data/clusters.parquet"),
        description="Path to the clusters parquet file.",
    )
    target: str = Field(
        default="PKZB_TZP",
        description="Target column name in the labels file.",
    )
    baseline: Optional[str] = Field(
        default=None,
        description="Optional baseline column name for delta learning.",
    )

    @model_validator(mode="after")
    def check_target_and_baseline_distinct(self) -> "DataSettings":
        """Ensure target and baseline columns are not identical."""
        if self.baseline is not None and self.target == self.baseline:
            raise ValueError(
                f"Target and baseline cannot be the same! Both are set to: \
                '{self.target}'"
            )
        return self


class NestedCVCandidateSettings(BaseSettings):
    """Candidate model/featurizer settings for nested CV."""

    molecule_featurizer: MoleculeFeaturizerConfig = Field(
        default_factory=CoulombEigenvalueConfig,
        description="Configuration for the molecule featurization.",
    )
    model: ModelConfig = Field(
        default_factory=RidgeConfig,
        description="Configuration for the regression model.",
    )


class NestedCVSettings(BaseSettings):
    """Configuration for nested cross-validation with cluster-based splitting."""

    model_config = SettingsConfigDict(cli_parse_args=True, extra="ignore")
    config_file_path: Optional[Path] = Field(
        default=None,
        exclude=True,
        description="Optional JSON config file path.",
    )
    data: DataSettings = Field(
        default_factory=DataSettings,
        description="Shared dataset settings for all candidates.",
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to include baseline as a model feature.",
    )
    use_delta_ml: bool = Field(
        default=False,
        description="Whether to predict delta instead of target.",
    )
    train_candidates: list[NestedCVCandidateSettings] = Field(
        default_factory=list,
        description=(
            "Full training configs to search over (featurizer + model + "
            "hyperparameters)."
        ),
    )
    outer_folds: int = Field(
        default=5,
        ge=2,
        description="Number of outer cross-validation folds.",
    )
    inner_folds: int = Field(
        default=3,
        ge=2,
        description="Number of inner cross-validation folds.",
    )
    holdout_cluster_min_size: int = Field(
        default=1000,
        ge=1,
        description=(
            "Minimum cluster size to include in inner CV. Smaller clusters "
            "form the holdout set."
        ),
    )
    selection_metric: str = Field(
        default="mae",
        description=(
            "Metric name used to select the best candidate in the inner loop."
        ),
    )
    random_state: int = Field(
        default=42,
        description="Random seed for splitting.",
    )
    experiment_dir: Path = Field(
        default=Path("experiments"),
        description="Base directory for saving experiment outputs.",
    )

    @model_validator(mode="after")
    def check_candidates_not_empty(self) -> "NestedCVSettings":
        """Ensure at least one training candidate is provided."""
        if not self.train_candidates:
            raise ValueError("At least one train candidate must be specified.")
        return self

    @model_validator(mode="after")
    def only_use_baseline_if_provided(self) -> "NestedCVSettings":
        """Ensure baseline_as_input is only used when a baseline is specified."""
        if self.use_baseline_as_input and self.data.baseline is None:
            raise ValueError(
                "use_baseline_as_input is set to True, but no baseline is "
                "specified in the data settings."
            )
        return self

    @model_validator(mode="after")
    def check_delta_ml_requirements(self) -> "NestedCVSettings":
        """Ensure delta ML is only used when a baseline is specified."""
        if self.use_delta_ml and self.data.baseline is None:
            raise ValueError(
                "Delta ML is enabled, but no baseline is specified in the "
                "data settings."
            )
        return self

    def save(self, path: Path) -> None:
        """Persist the current configuration as JSON.

        Args:
            path: Destination file path.

        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=4))

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Define the priority order of configuration sources.

        Order: init → CLI args → JSON file → environment variables.

        Returns:
            Tuple of settings sources in resolution order.

        """
        return (
            init_settings,
            CliSettingsSource(settings_cls, cli_parse_args=True),
            JsonFromCliSource(settings_cls),
            env_settings,
        )


class DLTrainSettings(BaseSettings):
    """Training hyperparameters for deep learning models."""

    batch_size: int = 256
    max_epochs: int = 100
    lr: float = 0.001
    device: str = "cpu"
    patience: int = 15


class DLSettings(BaseSettings):
    """Configuration for deep learning delta-learning experiments."""

    model_config = SettingsConfigDict(cli_parse_args=True, extra="ignore")
    config_file_path: Optional[Path] = Field(
        default=None,
        exclude=True,
        description="Optional JSON config file path.",
    )
    data: DataSettings = Field(
        default_factory=DataSettings,
        description="Dataset settings.",
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to include baseline as a model feature.",
    )
    use_delta_ml: bool = Field(
        default=False,
        description="Whether to predict delta instead of target.",
    )
    model: DLModelConfig = Field(
        description="Configuration for the deep learning model.",
    )
    training: DLTrainSettings = Field(
        default_factory=DLTrainSettings,
        description="Training hyperparameters.",
    )
    experiment_dir: Path = Field(
        default=Path("experiments"),
        description="Base directory for saving experiment outputs.",
    )

    @model_validator(mode="after")
    def check_baseline_required_for_delta(self) -> "DLSettings":
        """Ensure delta ML is only used when a baseline is specified."""
        if self.use_delta_ml and self.data.baseline is None:
            raise ValueError(
                "Delta ML is enabled, but no baseline is specified in the "
                "data settings."
            )
        return self

    @model_validator(mode="after")
    def check_baseline_as_input_requires_baseline(self) -> "DLSettings":
        """Ensure baseline_as_input is only used when a baseline is specified."""
        if self.use_baseline_as_input and self.data.baseline is None:
            raise ValueError(
                "use_baseline_as_input is set to True, but no baseline is "
                "specified in the data settings."
            )
        return self

    def save(self, path: Path) -> None:
        """Persist the current configuration as JSON.

        Args:
            path: Destination file path.

        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=4))

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Define the priority order of configuration sources.

        Order: init → CLI args → JSON file → environment variables.

        Returns:
            Tuple of settings sources in resolution order.

        """
        return (
            init_settings,
            CliSettingsSource(settings_cls, cli_parse_args=True),
            JsonFromCliSource(settings_cls),
            env_settings,
        )


NestedCVCandidateSettings.model_rebuild()
NestedCVSettings.model_rebuild()
DLSettings.model_rebuild()
