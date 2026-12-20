"""MongoDB access: the prediction log and the history of monitoring checks.

Each prediction is one document holding the model inputs, the score, the model version that
produced it and, once the outcome is known, the actual result. A document store suits this
well: the inputs are a nested object that can gain fields as the model evolves, and the
outcome is filled in later by a simple update.

Example document in `predictions`:

    {
      "prediction_id": "6f1c...", "logged_at": ISODate(...), "model_version": "1",
      "score": 0.07, "will_subscribe": false, "source": "api",
      "features": {"age": 41, "job": "technician", ...},
      "outcome": 1, "outcome_at": ISODate(...)
    }
"""

import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from bank_mlops.config import Settings
from bank_mlops.data import FEATURES, TARGET

Document = dict[str, Any]


def connect(settings: Settings) -> Database[Document]:
    """Open the project database. Fails fast (3 s) if MongoDB is not reachable."""
    client: MongoClient[Document] = MongoClient(
        settings.mongodb_uri, serverSelectionTimeoutMS=3000, tz_aware=True
    )
    return client[settings.mongodb_db]


class PredictionLog:
    """Write predictions and outcomes, and read them back as DataFrames for monitoring."""

    def __init__(self, collection: Collection[Document]) -> None:
        self._collection = collection

    def ensure_indexes(self) -> None:
        self._collection.create_index("prediction_id", unique=True)
        self._collection.create_index([("logged_at", ASCENDING)])

    def log(
        self,
        rows: Sequence[Mapping[str, Any]],
        scores: Sequence[float],
        *,
        model_version: str,
        threshold: float,
        source: str = "api",
    ) -> list[str]:
        """Insert one document per scored row and return the new prediction ids."""
        now = datetime.now(UTC)
        documents = [
            {
                "prediction_id": uuid.uuid4().hex,
                "logged_at": now,
                "model_version": model_version,
                "score": float(score),
                "will_subscribe": bool(score >= threshold),
                "source": source,
                "features": {name: row[name] for name in FEATURES},
                "outcome": None,
                "outcome_at": None,
            }
            for row, score in zip(rows, scores, strict=True)
        ]
        if documents:
            self._collection.insert_many(documents)
        return [str(d["prediction_id"]) for d in documents]

    def record_outcomes(self, outcomes: Mapping[str, int]) -> int:
        """Attach actual outcomes (1 = subscribed) to earlier predictions. Returns matches."""
        if not outcomes:
            return 0
        now = datetime.now(UTC)
        matched = 0
        # One update per outcome value (0 or 1) rather than one per prediction.
        for value in sorted(set(outcomes.values())):
            ids = [pid for pid, outcome in outcomes.items() if outcome == value]
            result = self._collection.update_many(
                {"prediction_id": {"$in": ids}},
                {"$set": {"outcome": int(value), "outcome_at": now}},
            )
            matched += result.matched_count
        return matched

    def recent(self, limit: int) -> pd.DataFrame:
        """The latest `limit` predictions, oldest first."""
        # A batch shares one timestamp, so _id (insertion order) breaks ties.
        newest_first = [("logged_at", DESCENDING), ("_id", DESCENDING)]
        cursor = self._collection.find({}).sort(newest_first).limit(limit)
        return _to_frame(list(cursor)[::-1])

    def labelled(
        self, *, model_version: str | None = None, after: datetime | None = None
    ) -> pd.DataFrame:
        """Predictions whose outcome is known, oldest first, optionally filtered."""
        query: Document = {"outcome": {"$ne": None}}
        if model_version is not None:
            query["model_version"] = model_version
        if after is not None:
            query["logged_at"] = {"$gt": after}
        oldest_first = [("logged_at", ASCENDING), ("_id", ASCENDING)]
        return _to_frame(list(self._collection.find(query).sort(oldest_first)))

    def stats(self) -> Document:
        """Counts for the dashboard: total, labelled, and predictions per model version."""
        versions = self._collection.distinct("model_version")
        return {
            "total": self._collection.count_documents({}),
            "labelled": self._collection.count_documents({"outcome": {"$ne": None}}),
            "by_version": {
                str(v): self._collection.count_documents({"model_version": v})
                for v in sorted(versions, key=_version_key)
            },
        }


class MonitoringRuns:
    """History of drift and performance checks, newest first when read."""

    def __init__(self, collection: Collection[Document]) -> None:
        self._collection = collection

    def save(self, run: Mapping[str, Any]) -> None:
        self._collection.insert_one(dict(run))

    def latest(self, limit: int = 30) -> list[Document]:
        cursor = self._collection.find({}, {"_id": 0}).sort("checked_at", DESCENDING).limit(limit)
        return list(cursor)


def _to_frame(documents: list[Document]) -> pd.DataFrame:
    """Flatten documents into one row each: features, score, version, outcome, timestamp."""
    columns = [*FEATURES, "score", "model_version", TARGET, "logged_at", "prediction_id"]
    if not documents:
        return pd.DataFrame(columns=columns)
    rows = [
        {
            **doc["features"],
            "score": doc["score"],
            "model_version": doc["model_version"],
            TARGET: doc["outcome"],
            "logged_at": doc["logged_at"],
            "prediction_id": doc["prediction_id"],
        }
        for doc in documents
    ]
    return pd.DataFrame(rows, columns=columns)


def _version_key(version: object) -> tuple[int, str]:
    text = str(version)
    return (int(text), text) if text.isdigit() else (10**9, text)
