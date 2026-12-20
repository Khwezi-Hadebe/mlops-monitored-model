import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bank_mlops.api.app import create_app
from bank_mlops.api.model_provider import LoadedModel, ModelProvider
from bank_mlops.config import Settings
from bank_mlops.simulate import replay
from bank_mlops.storage import MonitoringRuns, PredictionLog
from tests.factories import make_frame


def test_replay_scores_and_labels_each_period(
    settings: Settings,
    loaded_model: LoadedModel,
    prediction_log: PredictionLog,
    monitoring_runs: MonitoringRuns,
) -> None:
    provider = ModelProvider(lambda: loaded_model.version, lambda _v: loaded_model, 0)
    client = TestClient(create_app(settings, provider, prediction_log, monitoring_runs))
    production = pd.concat(
        [make_frame(40, period="2009-03"), make_frame(25, period="2009-04")], ignore_index=True
    )

    results = replay(client, production, ["2009-03", "2009-04"])

    assert [r.rows for r in results] == [40, 25]
    assert results[0].model_versions == ["1"]
    assert prediction_log.stats() == {"total": 65, "labelled": 65, "by_version": {"1": 65}}


def test_replay_rejects_unknown_periods() -> None:
    with pytest.raises(ValueError, match="2031-01"):
        replay(httpx.Client(), make_frame(5), ["2031-01"])
