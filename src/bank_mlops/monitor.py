"""The scheduled check: is the champion still fit for the traffic it is scoring?

Two signals, either of which can recommend a retrain:

1. Input drift: the share of monitored columns whose distribution in the latest window has
   moved away from the champion's training rows (Evidently, see `drift.py`).
2. Live performance: ROC AUC of the champion on recent predictions whose outcome is known.

A retrain also needs something new to learn from, so it is only recommended once enough
labelled predictions have arrived since the champion was trained. Without that guard a drift
alarm would retrain on the same data again and again.
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from bank_mlops.config import Settings
from bank_mlops.data import TARGET
from bank_mlops.drift import DriftResult, run_drift_report, save_html
from bank_mlops.model import Metrics, evaluate, json_safe
from bank_mlops.registry import RegisteredVersion
from bank_mlops.storage import MonitoringRuns, PredictionLog

log = logging.getLogger(__name__)

TRAINED_UNTIL_TAG = "trained_until"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one monitoring check."""

    model_version: str
    window_rows: int
    new_labelled_rows: int
    drift: DriftResult | None
    live_metrics: Metrics | None
    retrain: bool
    reasons: list[str]
    checked_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_document(self) -> dict[str, Any]:
        return {
            "checked_at": self.checked_at,
            "model_version": self.model_version,
            "window_rows": self.window_rows,
            "new_labelled_rows": self.new_labelled_rows,
            "drift": self.drift.to_dict() if self.drift else None,
            "live_metrics": json_safe(self.live_metrics) if self.live_metrics else None,
            "retrain": self.retrain,
            "reasons": self.reasons,
        }


def decide(
    drift: DriftResult | None,
    live_metrics: Metrics | None,
    new_labelled_rows: int,
    settings: Settings,
) -> tuple[bool, list[str]]:
    """Turn the two signals into a retrain decision with human-readable reasons."""
    alarms: list[str] = []
    if drift is not None and drift.drift_share >= settings.drift_share_threshold:
        alarms.append(
            f"Input drift in {drift.drift_share:.0%} of monitored columns "
            f"(threshold {settings.drift_share_threshold:.0%})"
        )
    live_auc = (live_metrics or {}).get("roc_auc", math.nan)
    if not math.isnan(live_auc) and live_auc < settings.roc_auc_floor:
        alarms.append(f"Live ROC AUC {live_auc:.3f} is below the floor {settings.roc_auc_floor}")

    if not alarms:
        return False, ["No alarm"]
    if new_labelled_rows < settings.min_new_labels_for_retrain:
        waiting = (
            f"Waiting for labels: {new_labelled_rows} new labelled rows, "
            f"{settings.min_new_labels_for_retrain} needed to retrain"
        )
        return False, [*alarms, waiting]
    return True, alarms


def trained_until(champion: RegisteredVersion) -> datetime | None:
    """Timestamp of the newest logged prediction the champion was trained on, if any."""
    value = champion.tags.get(TRAINED_UNTIL_TAG)
    return datetime.fromisoformat(value) if value else None


def run_check(
    settings: Settings,
    predictions: PredictionLog,
    runs: MonitoringRuns,
    champion: RegisteredVersion,
    reference: pd.DataFrame,
) -> CheckResult:
    """Run drift and performance checks on the latest window and store the result."""
    window = predictions.recent(settings.monitor_window)

    drift: DriftResult | None = None
    if len(window) >= settings.min_rows_for_drift:
        drift, snapshot = run_drift_report(reference, window, settings.drift_share_threshold)
        save_html(snapshot, settings.drift_report_path)
    else:
        log.info("Only %d rows logged; drift needs %d", len(window), settings.min_rows_for_drift)

    labelled = predictions.labelled(model_version=champion.version).tail(settings.monitor_window)
    live_metrics: Metrics | None = None
    if len(labelled) >= settings.min_labelled_for_performance:
        live_metrics = evaluate(labelled[TARGET].astype(int), labelled["score"].to_numpy())

    new_labelled = len(predictions.labelled(after=trained_until(champion)))
    retrain, reasons = decide(drift, live_metrics, new_labelled, settings)
    result = CheckResult(
        model_version=champion.version,
        window_rows=len(window),
        new_labelled_rows=new_labelled,
        drift=drift,
        live_metrics=live_metrics,
        retrain=retrain,
        reasons=reasons,
    )
    runs.save(result.to_document())
    log.info("Check for v%s: retrain=%s (%s)", champion.version, retrain, "; ".join(reasons))
    return result
