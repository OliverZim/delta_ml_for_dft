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

from dft_delta_learning.featurizers.molecules import (
    CoulombEigenvalueConfig,
    MoleculeFeaturizerConfig,
    SortedCoulombMatrixConfig,  # noqa: F401
)
from dft_delta_learning.pipeline.models import (
    KernelRidgeConfig,  # noqa: F401
    KernelRidgeWithNystromConfig,  # noqa: F401
    ModelConfig,
    RidgeConfig,
    RidgeWithRBFSamplerConfig,  # noqa: F401
)


class JsonFromCliSource(JsonConfigSettingsSource):
    """Load settings from a JSON file path provided via CLI or init data."""

    def __call__(self) -> dict[str, Any]:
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
        if self.baseline is not None and self.target == self.baseline:
            raise ValueError(
                f"Target and baseline cannot be the same! Both are set to: \
                '{self.target}'"
            )
        return self


class TrainSettings(BaseSettings):
    """Configuration for model training and evaluation."""

    n_folds: int = Field(
        default=5,
        ge=2,
        description="Number of cross-validation folds.",
    )
    test_size: float = Field(
        default=0.2,
        gt=0.0,
        lt=1.0,
        description="Fraction of data held out for testing.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed for splitting.",
    )
    data: DataSettings = Field(
        default_factory=DataSettings,
        description="Configuration for the dataset.",
    )
    molecule_featurizer: MoleculeFeaturizerConfig = Field(
        default_factory=CoulombEigenvalueConfig,
        description="Configuration for the molecule featurization.",
    )
    model: ModelConfig = Field(
        default_factory=RidgeConfig,
        description="Configuration for the regression model.",
    )
    use_baseline_as_input: bool = Field(
        default=False,
        description="Whether to include baseline as a model feature.",
    )
    use_delta_ml: bool = Field(
        default=False,
        description="Whether to predict delta instead of target.",
    )

    @model_validator(mode="after")
    def only_use_baseline_if_provided(self) -> "TrainSettings":
        if self.use_baseline_as_input and self.data.baseline is None:
            raise ValueError(
                "use_baseline_as_input is set to True, but no baseline is "
                "specified in the data settings."
            )
        return self

    @model_validator(mode="after")
    def check_delta_ml_requirements(self) -> "TrainSettings":
        if self.use_delta_ml and self.data.baseline is None:
            raise ValueError(
                "Delta ML is enabled, but no baseline is specified in the "
                "data settings."
            )
        return self


class ExperimentSettings(BaseSettings):
    """Top-level experiment configuration and settings sources."""

    model_config = SettingsConfigDict(cli_parse_args=True, extra="ignore")
    config_file_path: Optional[Path] = Field(
        default=None,
        exclude=True,
        description="Optional JSON config file path.",
    )
    experiment_dir: Path = Field(
        default=Path("experiments"),
        description="Base directory for saving experiment outputs.",
    )

    training_settings: TrainSettings = Field(
        default_factory=TrainSettings,
        description="Configuration for model training and evaluation.",
    )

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
        """Customize settings source priority for experiment configs.

        Args:
            settings_cls: Settings class used to resolve sources.
            init_settings: Initial settings source.
            env_settings: Environment variable settings source.
            dotenv_settings: Dotenv settings source.
            file_secret_settings: File secret settings source.

        Returns:
            Ordered tuple of settings sources.
        """
        return (
            init_settings,
            CliSettingsSource(settings_cls, cli_parse_args=True),
            JsonFromCliSource(settings_cls),
            env_settings,
        )


class SweepSettings(BaseSettings):
    """Configuration for running a sweep by explicitly defining training runs."""

    runs: list[TrainSettings] = Field(
        default_factory=list,
        description="Explicit list of training runs to execute.",
    )

    @model_validator(mode="after")
    def check_runs_not_empty(self) -> "SweepSettings":
        if not self.runs:
            raise ValueError("At least one run must be specified in the sweep.")
        return self


class SweepExperimentSettings(BaseSettings):
    """Top-level configuration for sweep execution."""

    model_config = SettingsConfigDict(cli_parse_args=True, extra="ignore")
    config_file_path: Optional[Path] = Field(
        default=None,
        exclude=True,
        description="Optional JSON config file path.",
    )
    experiment_dir: Path = Field(
        default=Path("experiments"),
        description="Base directory for saving experiment outputs.",
    )

    sweep_settings: SweepSettings = Field(
        default_factory=SweepSettings,
        description="Sweep run configurations.",
    )

    def save(self, path: Path) -> None:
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
        return (
            init_settings,
            CliSettingsSource(settings_cls, cli_parse_args=True),
            JsonFromCliSource(settings_cls),
            env_settings,
        )


TrainSettings.model_rebuild()
ExperimentSettings.model_rebuild()
SweepSettings.model_rebuild()
SweepExperimentSettings.model_rebuild()
