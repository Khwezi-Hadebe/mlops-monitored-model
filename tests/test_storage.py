from datetime import UTC, datetime, timedelta

from bank_mlops.data import FEATURES, TARGET
from bank_mlops.storage import MonitoringRuns, PredictionLog
from tests.factories import make_frame, records


def log_rows(log: PredictionLog, n: int, version: str = "1") -> list[str]:
    rows = records(make_frame(n=n))
    return log.log(rows, [0.2] * n, model_version=version, threshold=0.5)


def test_log_stores_features_score_and_version(prediction_log: PredictionLog) -> None:
    ids = log_rows(prediction_log, 3)
    assert len(set(ids)) == 3
    frame = prediction_log.recent(10)
    assert frame["prediction_id"].tolist() == ids
    assert frame["model_version"].unique().tolist() == ["1"]
    assert set(FEATURES) <= set(frame.columns)
    assert frame[TARGET].isna().all()


def test_outcomes_are_attached_to_matching_predictions(prediction_log: PredictionLog) -> None:
    ids = log_rows(prediction_log, 3)
    matched = prediction_log.record_outcomes({ids[0]: 1, ids[1]: 0, "unknown-id": 1})
    assert matched == 2
    labelled = prediction_log.labelled()
    assert labelled["prediction_id"].tolist() == ids[:2]
    assert labelled[TARGET].tolist() == [1, 0]


def test_labelled_filters_by_version_and_time(prediction_log: PredictionLog) -> None:
    first = log_rows(prediction_log, 2, version="1")
    cutoff = datetime.now(UTC)
    second = log_rows(prediction_log, 2, version="2")
    # Make the second batch strictly newer than the cutoff, whatever the clock resolution.
    prediction_log._collection.update_many(
        {"prediction_id": {"$in": second}},
        {"$set": {"logged_at": cutoff + timedelta(seconds=1)}},
    )
    prediction_log.record_outcomes({pid: 1 for pid in first + second})
    assert len(prediction_log.labelled(model_version="2")) == 2
    assert prediction_log.labelled(after=cutoff)["prediction_id"].tolist() == second


def test_recent_returns_latest_rows_oldest_first(prediction_log: PredictionLog) -> None:
    ids = log_rows(prediction_log, 5)
    assert len(prediction_log.recent(2)) == 2
    assert prediction_log.recent(10)["prediction_id"].tolist() == ids


def test_stats_counts_per_version(prediction_log: PredictionLog) -> None:
    ids = log_rows(prediction_log, 3, version="1")
    log_rows(prediction_log, 2, version="10")
    log_rows(prediction_log, 1, version="2")
    prediction_log.record_outcomes({ids[0]: 0})
    stats = prediction_log.stats()
    assert stats["total"] == 6
    assert stats["labelled"] == 1
    assert list(stats["by_version"]) == ["1", "2", "10"]


def test_empty_log_gives_empty_frame(prediction_log: PredictionLog) -> None:
    assert prediction_log.recent(5).empty
    assert prediction_log.record_outcomes({}) == 0


def test_monitoring_runs_are_returned_newest_first(monitoring_runs: MonitoringRuns) -> None:
    now = datetime.now(UTC)
    monitoring_runs.save({"checked_at": now - timedelta(hours=1), "retrain": False})
    monitoring_runs.save({"checked_at": now, "retrain": True})
    runs = monitoring_runs.latest()
    assert [r["retrain"] for r in runs] == [True, False]
    assert "_id" not in runs[0]
