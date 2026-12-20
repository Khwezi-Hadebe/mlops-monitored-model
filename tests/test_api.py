from typing import Any

import pytest
from fastapi.testclient import TestClient

from bank_mlops.api.app import create_app
from bank_mlops.api.model_provider import LoadedModel, ModelProvider
from bank_mlops.api.schemas import EXAMPLE_CUSTOMER
from bank_mlops.config import Settings
from bank_mlops.storage import MonitoringRuns, PredictionLog


def provider_for(model: LoadedModel | None) -> ModelProvider:
    return ModelProvider(
        resolve=lambda: model.version if model else None,
        load=lambda _version: model,  # type: ignore[arg-type,return-value]
        refresh_seconds=0,
    )


@pytest.fixture
def client(
    settings: Settings,
    loaded_model: LoadedModel,
    prediction_log: PredictionLog,
    monitoring_runs: MonitoringRuns,
) -> TestClient:
    app = create_app(settings, provider_for(loaded_model), prediction_log, monitoring_runs)
    return TestClient(app)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info_shows_the_champion(client: TestClient) -> None:
    body = client.get("/model").json()
    assert body["version"] == "1"
    assert body["alias"] == "champion"
    assert "roc_auc" in body["holdout_metrics"]


def test_predict_scores_and_logs(client: TestClient, prediction_log: PredictionLog) -> None:
    body = client.post("/predict", json=EXAMPLE_CUSTOMER).json()
    assert 0 <= body["probability"] <= 1
    assert body["model_version"] == "1"
    logged = prediction_log.recent(5)
    assert logged["prediction_id"].tolist() == [body["prediction_id"]]


def test_batch_then_feedback_labels_the_predictions(
    client: TestClient, prediction_log: PredictionLog
) -> None:
    customers = [EXAMPLE_CUSTOMER, {**EXAMPLE_CUSTOMER, "age": 70, "poutcome": "success"}]
    predictions = client.post("/predict/batch", json={"customers": customers}).json()["predictions"]
    assert len(predictions) == 2

    outcomes = [{"prediction_id": p["prediction_id"], "subscribed": True} for p in predictions]
    feedback = client.post("/feedback", json={"outcomes": outcomes}).json()
    assert feedback == {"received": 2, "matched": 2}
    assert prediction_log.stats()["labelled"] == 2


@pytest.mark.parametrize("change", [{"age": 5}, {"pdays": -1}, {"job": ""}, {"month": "september"}])
def test_invalid_input_is_rejected(client: TestClient, change: dict[str, Any]) -> None:
    response = client.post("/predict", json={**EXAMPLE_CUSTOMER, **change})
    assert response.status_code == 422


def test_missing_champion_returns_503(
    settings: Settings, prediction_log: PredictionLog, monitoring_runs: MonitoringRuns
) -> None:
    app = create_app(settings, provider_for(None), prediction_log, monitoring_runs)
    response = TestClient(app).post("/predict", json=EXAMPLE_CUSTOMER)
    assert response.status_code == 503
    assert "make train" in response.json()["detail"]


def test_scoring_survives_a_logging_outage(
    settings: Settings, loaded_model: LoadedModel, monitoring_runs: MonitoringRuns
) -> None:
    class BrokenLog(PredictionLog):
        def __init__(self) -> None:
            pass

        def log(self, *args: Any, **kwargs: Any) -> list[str]:
            raise ConnectionError("MongoDB unavailable")

    app = create_app(settings, provider_for(loaded_model), BrokenLog(), monitoring_runs)
    body = TestClient(app).post("/predict", json=EXAMPLE_CUSTOMER).json()
    assert body["prediction_id"] is None
    assert 0 <= body["probability"] <= 1


def test_monitoring_summary_and_missing_report(client: TestClient) -> None:
    client.post("/predict", json=EXAMPLE_CUSTOMER)
    summary = client.get("/monitoring/summary").json()
    assert summary["traffic"]["total"] == 1
    assert summary["checks"] == []
    assert summary["report_available"] is False
    assert client.get("/monitoring/report").status_code == 404


def test_dashboard_and_its_assets_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Term deposit propensity model" in page.text
    for asset in ["tokens.css", "styles.css", "dashboard.js"]:
        assert client.get(f"/static/{asset}").status_code == 200


def test_summary_exposes_thresholds_for_the_dashboard(
    client: TestClient, settings: Settings
) -> None:
    thresholds = client.get("/monitoring/summary").json()["thresholds"]
    assert thresholds == {
        "drift_share": settings.drift_share_threshold,
        "roc_auc_floor": settings.roc_auc_floor,
    }
