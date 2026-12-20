from pathlib import Path

import pytest
from pydantic import ValidationError

from bank_mlops.config import Settings


def test_defaults_point_at_local_services() -> None:
    settings = Settings()
    assert settings.mlflow_tracking_uri.startswith("sqlite:///")
    assert settings.mongodb_uri == "mongodb://localhost:27017"
    assert settings.processed_dir == Path("data/processed")


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRIFT_SHARE_THRESHOLD", "0.5")
    monkeypatch.setenv("MONGODB_DB", "other")
    settings = Settings()
    assert settings.drift_share_threshold == 0.5
    assert settings.mongodb_db == "other"


def test_rejects_out_of_range_threshold() -> None:
    with pytest.raises(ValidationError):
        Settings(decision_threshold=1.5)
