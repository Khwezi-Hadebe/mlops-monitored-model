"""Shared fixtures. Tests never need network access, MongoDB or an MLflow server."""

from pathlib import Path
from typing import Any

import mongomock
import pandas as pd
import pytest

from bank_mlops import data
from bank_mlops.api.model_provider import LoadedModel
from bank_mlops.config import Settings
from bank_mlops.model import TrainedModel, fit_and_evaluate
from bank_mlops.registry import RegisteredVersion
from bank_mlops.storage import MonitoringRuns, PredictionLog
from tests.factories import make_frame


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder so a developer's `.env` and data never leak in."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings that keep MLflow, data and reports inside the test's temporary folder."""
    return Settings(
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        model_refresh_seconds=0,
        min_rows_for_drift=50,
        min_labelled_for_performance=50,
        monitor_window=300,
    )


@pytest.fixture
def prepared_data(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write a small reference (2008, high rates) and production (2009, low rates) split."""
    reference = make_frame(n=600, seed=1, euribor=4.9, period="2008-06")
    production = pd.concat(
        [
            make_frame(n=150, seed=2, euribor=1.3, period="2009-04"),
            make_frame(n=150, seed=3, euribor=0.9, period="2009-05"),
        ],
        ignore_index=True,
    )
    settings.processed_dir.mkdir(parents=True)
    reference.to_parquet(settings.processed_dir / data.REFERENCE_FILE, index=False)
    production.to_parquet(settings.processed_dir / data.PRODUCTION_FILE, index=False)
    return reference, production


@pytest.fixture
def mongo_db() -> Any:
    """An in-memory stand-in for MongoDB with the same API as pymongo."""
    return mongomock.MongoClient(tz_aware=True)["test"]


@pytest.fixture
def prediction_log(mongo_db: Any) -> PredictionLog:
    log = PredictionLog(mongo_db["predictions"])
    log.ensure_indexes()
    return log


@pytest.fixture
def monitoring_runs(mongo_db: Any) -> MonitoringRuns:
    return MonitoringRuns(mongo_db["monitoring_runs"])


@pytest.fixture(scope="session")
def fitted_model() -> TrainedModel:
    """A small model fitted once per test session on synthetic 2008-like rows."""
    df = make_frame(n=600, seed=7)
    return fit_and_evaluate(df.iloc[:480], df.iloc[480:], seed=0)


@pytest.fixture
def loaded_model(fitted_model: TrainedModel) -> LoadedModel:
    version = RegisteredVersion("bank-term-deposit", "1", "run-1", {"trigger": "initial"})
    return LoadedModel(version, fitted_model.pipeline, fitted_model.holdout_metrics)
