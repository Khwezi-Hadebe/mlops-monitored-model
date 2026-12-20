import math

import pandas as pd

from bank_mlops.config import Settings
from bank_mlops.drift import DriftResult
from bank_mlops.monitor import decide, run_check, trained_until
from bank_mlops.registry import RegisteredVersion
from bank_mlops.storage import MonitoringRuns, PredictionLog
from tests.factories import make_frame, records


def drift(share: float) -> DriftResult:
    return DriftResult(share, [], {}, reference_rows=100, current_rows=100)


def test_no_alarm_means_no_retrain() -> None:
    retrain, reasons = decide(drift(0.1), {"roc_auc": 0.8}, 10_000, Settings())
    assert not retrain
    assert reasons == ["No alarm"]


def test_drift_with_enough_labels_triggers_retrain() -> None:
    retrain, reasons = decide(drift(0.5), None, 10_000, Settings())
    assert retrain
    assert reasons[0].startswith("Input drift in 50%")


def test_low_live_auc_triggers_retrain() -> None:
    retrain, reasons = decide(None, {"roc_auc": 0.55}, 10_000, Settings())
    assert retrain
    assert "below the floor" in reasons[0]


def test_alarm_without_new_labels_waits() -> None:
    retrain, reasons = decide(drift(0.9), {"roc_auc": 0.5}, 10, Settings())
    assert not retrain
    assert reasons[-1].startswith("Waiting for labels")


def test_nan_auc_is_not_an_alarm() -> None:
    retrain, _ = decide(None, {"roc_auc": math.nan}, 10_000, Settings())
    assert not retrain


def test_trained_until_reads_the_version_tag() -> None:
    version = RegisteredVersion("m", "2", "r", {"trained_until": "2026-01-01T00:00:00+00:00"})
    stamp = trained_until(version)
    assert stamp is not None and stamp.year == 2026
    assert trained_until(RegisteredVersion("m", "1", "r", {})) is None


def test_run_check_flags_shifted_traffic_and_stores_the_result(
    settings: Settings,
    prediction_log: PredictionLog,
    monitoring_runs: MonitoringRuns,
) -> None:
    reference = make_frame(n=600, seed=1, euribor=4.9)
    traffic = make_frame(n=300, seed=2, euribor=1.0)
    ids = prediction_log.log(
        records(traffic), [0.05] * len(traffic), model_version="1", threshold=0.5
    )
    prediction_log.record_outcomes(dict(zip(ids, traffic["subscribed"].astype(int), strict=True)))
    settings.min_new_labels_for_retrain = 100

    champion = RegisteredVersion("bank-term-deposit", "1", "run", {})
    result = run_check(settings, prediction_log, monitoring_runs, champion, reference)

    assert result.drift is not None and result.drift.drift_share >= 0.3
    assert result.live_metrics is not None
    assert result.new_labelled_rows == 300
    assert result.retrain
    assert settings.drift_report_path.exists()
    stored = monitoring_runs.latest()
    assert stored[0]["retrain"] is True
    assert stored[0]["drift"]["drifted_columns"]


def test_run_check_skips_drift_on_a_tiny_window(
    settings: Settings, prediction_log: PredictionLog, monitoring_runs: MonitoringRuns
) -> None:
    rows = records(make_frame(n=10))
    prediction_log.log(rows, [0.1] * 10, model_version="1", threshold=0.5)
    champion = RegisteredVersion("bank-term-deposit", "1", "run", {})
    result = run_check(settings, prediction_log, monitoring_runs, champion, pd.DataFrame())
    assert result.drift is None
    assert not result.retrain
