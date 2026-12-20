"""FastAPI service: score clients with the champion, log every prediction, accept outcomes.

Run with `make serve`, which calls `uvicorn bank_mlops.api.app:create_default_app --factory`.
`create_app` takes its collaborators as arguments so tests can pass in-memory versions.
"""

import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from bank_mlops.api.model_provider import LoadedModel, ModelProvider
from bank_mlops.api.schemas import (
    BatchRequest,
    BatchResponse,
    Customer,
    FeedbackRequest,
    FeedbackResponse,
    ModelInfo,
    MonitoringSummary,
    Prediction,
)
from bank_mlops.config import Settings, get_settings
from bank_mlops.data import FEATURES
from bank_mlops.model import json_safe, predict_proba
from bank_mlops.storage import MonitoringRuns, PredictionLog, connect

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings,
    provider: ModelProvider,
    predictions: PredictionLog,
    monitoring: MonitoringRuns,
) -> FastAPI:
    app = FastAPI(
        title="Term deposit propensity service",
        version="1.0.0",
        description="Scores clients with the MLflow champion and logs every prediction to MongoDB.",
    )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def champion() -> LoadedModel:
        loaded = provider.current()
        if loaded is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "No champion model is registered yet. Run `make train` first.",
            )
        return loaded

    Champion = Annotated[LoadedModel, Depends(champion)]

    def score(customers: list[Customer], model: LoadedModel, source: str) -> list[Prediction]:
        rows = [c.model_dump() for c in customers]
        scores = predict_proba(model.pipeline, pd.DataFrame(rows, columns=FEATURES))
        version = model.version.version
        ids: list[str | None]
        try:
            ids = list(
                predictions.log(
                    rows,
                    scores.tolist(),
                    model_version=version,
                    threshold=settings.decision_threshold,
                    source=source,
                )
            )
        except Exception:
            # Scoring still succeeds if the log is down; the missing id makes the gap visible.
            log.exception("Could not log %d predictions", len(rows))
            ids = [None] * len(rows)
        return [
            Prediction(
                prediction_id=pid,
                probability=round(float(p), 4),
                will_subscribe=bool(p >= settings.decision_threshold),
                model_version=version,
            )
            for pid, p in zip(ids, scores, strict=True)
        ]

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model", response_model=ModelInfo)
    def model_info(model: Champion) -> ModelInfo:
        return ModelInfo(
            name=model.version.name,
            version=model.version.version,
            alias=settings.champion_alias,
            tags=model.version.tags,
            holdout_metrics=json_safe(model.holdout_metrics),
        )

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer, model: Champion) -> Prediction:
        return score([customer], model, source="api")[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(request: BatchRequest, model: Champion) -> BatchResponse:
        return BatchResponse(predictions=score(request.customers, model, source="batch"))

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(request: FeedbackRequest) -> FeedbackResponse:
        """Record what actually happened, so live performance can be measured."""
        outcomes = {o.prediction_id: int(o.subscribed) for o in request.outcomes}
        return FeedbackResponse(
            received=len(outcomes), matched=predictions.record_outcomes(outcomes)
        )

    @app.get("/monitoring/summary", response_model=MonitoringSummary)
    def monitoring_summary() -> MonitoringSummary:
        return MonitoringSummary(
            traffic=predictions.stats(),
            checks=monitoring.latest(),
            report_available=settings.drift_report_path.exists(),
            thresholds={
                "drift_share": settings.drift_share_threshold,
                "roc_auc_floor": settings.roc_auc_floor,
            },
        )

    @app.get("/monitoring/report", response_class=FileResponse)
    def drift_report() -> FileResponse:
        """The latest Evidently drift report as HTML."""
        path = settings.drift_report_path
        if not path.exists():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No drift report yet. Run make monitor.")
        return FileResponse(path, media_type="text/html")

    return app


def create_default_app() -> FastAPI:
    """Wire the app to MLflow and MongoDB using environment settings."""
    settings = get_settings()
    database = connect(settings)
    predictions = PredictionLog(database[settings.predictions_collection])
    try:
        predictions.ensure_indexes()
    except Exception:
        log.warning("MongoDB not reachable at startup; predictions will not be logged until it is")
    return create_app(
        settings,
        ModelProvider.from_registry(settings),
        predictions,
        MonitoringRuns(database[settings.monitoring_collection]),
    )
