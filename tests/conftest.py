"""Shared fixtures. Tests never need network access, MongoDB or an MLflow server."""

from pathlib import Path

import pandas as pd
import pytest

from bank_mlops import data
from bank_mlops.config import Settings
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
