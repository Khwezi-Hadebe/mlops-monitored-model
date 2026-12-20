"""Runtime configuration, read from environment variables (and `.env`) with safe local defaults.

Every component (training, API, monitor, retrain) reads the same `Settings`, so a value such as
the registered model name or the drift threshold is defined once.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunable settings. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Folders (relative to the working directory, which is the project root for `make` targets).
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")

    # Rows up to and including this month train the first model; later months are replayed
    # as production traffic.
    reference_end_period: str = Field(default="2008-12", pattern=r"^\d{4}-\d{2}$")

    # MLflow: tracking server or local SQLite file, and the registered model it serves.
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "bank-term-deposit"
    registered_model_name: str = "bank-term-deposit"
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"

    # MongoDB: where every prediction (inputs, score, model version) and its later outcome land.
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "mlops_monitored_model"
    predictions_collection: str = "predictions"
    monitoring_collection: str = "monitoring_runs"

    # API behaviour.
    decision_threshold: float = Field(default=0.5, gt=0, lt=1)
    model_refresh_seconds: float = Field(default=60.0, ge=0)

    # Monitoring and the retraining trigger.
    monitor_window: int = Field(default=1000, gt=0)
    min_rows_for_drift: int = Field(default=200, gt=0)
    drift_share_threshold: float = Field(default=0.3, gt=0, le=1)
    min_labelled_for_performance: int = Field(default=200, gt=0)
    roc_auc_floor: float = Field(default=0.70, gt=0, lt=1)
    min_new_labels_for_retrain: int = Field(default=500, gt=0)
    retrain_window_rows: int = Field(default=15000, gt=0)
    min_promotion_gain: float = Field(default=0.0, ge=0)

    random_seed: int = 42

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def drift_report_path(self) -> Path:
        return self.reports_dir / "drift" / "latest.html"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (cached, so `.env` is read once)."""
    return Settings()
