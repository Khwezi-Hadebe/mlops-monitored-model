"""Replay production months against the running API, as if the calls were happening live.

For each month: send the clients to `/predict/batch`, then send the real outcomes to
`/feedback`, the way a CRM would report back once each client has decided. Works with any
`httpx.Client`, including FastAPI's `TestClient`, so the demo can run fully in-process.
"""

import logging
from dataclasses import dataclass

import httpx
import numpy as np
import pandas as pd

from bank_mlops.data import FEATURES, PERIOD, TARGET
from bank_mlops.model import Metrics, evaluate

log = logging.getLogger(__name__)

BATCH_SIZE = 1000


@dataclass(frozen=True)
class ReplayedPeriod:
    period: str
    rows: int
    model_versions: list[str]
    metrics: Metrics


def replay_period(client: httpx.Client, rows: pd.DataFrame, period: str) -> ReplayedPeriod:
    """Score every row of one period through the API and report the outcomes back."""
    scores: list[float] = []
    versions: set[str] = set()
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows.iloc[start : start + BATCH_SIZE]
        customers = batch[FEATURES].to_dict(orient="records")
        response = client.post("/predict/batch", json={"customers": customers})
        response.raise_for_status()
        predictions = response.json()["predictions"]

        outcomes = [
            {"prediction_id": p["prediction_id"], "subscribed": bool(actual)}
            for p, actual in zip(predictions, batch[TARGET], strict=True)
            if p["prediction_id"] is not None
        ]
        if outcomes:
            client.post("/feedback", json={"outcomes": outcomes}).raise_for_status()
        scores.extend(p["probability"] for p in predictions)
        versions.update(p["model_version"] for p in predictions)

    result = ReplayedPeriod(
        period=period,
        rows=len(rows),
        model_versions=sorted(versions),
        metrics=evaluate(rows[TARGET], np.array(scores)),
    )
    log.info(
        "Replayed %s: %d rows, mean score %.3f vs actual rate %.3f (model v%s)",
        period,
        result.rows,
        result.metrics["mean_score"],
        result.metrics["actual_rate"],
        ",".join(result.model_versions),
    )
    return result


def replay(
    client: httpx.Client, production: pd.DataFrame, periods: list[str]
) -> list[ReplayedPeriod]:
    """Replay the given periods in order."""
    unknown = sorted(set(periods) - set(production[PERIOD]))
    if unknown:
        raise ValueError(f"Periods not in the production data: {unknown}")
    return [
        replay_period(client, production[production[PERIOD] == period], period)
        for period in periods
    ]
