"""Run the whole loop month by month: serve, log, monitor, retrain, promote.

This is the same code path as production, driven in one process so it can run anywhere:

    replay a month through the API  ->  monitor check  ->  retrain if recommended  ->  next month

By default the prediction log is an in-memory MongoDB stand-in (mongomock, a dev dependency),
so no database is needed. With `--live-mongo` it writes to the configured MongoDB instead,
which also fills the dashboard. The MLflow registry is always the configured one.
"""

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient
from pymongo.database import Database

from bank_mlops import registry
from bank_mlops.api.app import create_app
from bank_mlops.api.model_provider import ModelProvider
from bank_mlops.config import Settings
from bank_mlops.data import PERIOD, load_processed
from bank_mlops.model import evaluate_by_period
from bank_mlops.monitor import CheckResult, run_check
from bank_mlops.reporting import markdown_table, write_markdown
from bank_mlops.retrain import RetrainOutcome, retrain
from bank_mlops.simulate import ReplayedPeriod, replay_period
from bank_mlops.storage import MonitoringRuns, PredictionLog, connect

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DemoStep:
    replayed: ReplayedPeriod
    check: CheckResult
    retrain: RetrainOutcome | None


def in_memory_database(settings: Settings) -> Database[dict[str, Any]]:
    try:
        import mongomock
    except ImportError as error:  # pragma: no cover - only without dev dependencies
        raise SystemExit("The in-memory demo needs dev dependencies: run `uv sync`.") from error
    database: Database[dict[str, Any]] = mongomock.MongoClient(tz_aware=True)[settings.mongodb_db]
    return database


def run_demo(
    settings: Settings, database: Database[dict[str, Any]], *, create_indexes: bool
) -> list[DemoStep]:
    """Replay every production month and react the way the scheduled workflow would.

    mongomock checks a unique index by scanning every document on each insert, which makes
    the in-memory run quadratic, so indexes are only created on a real MongoDB.
    """
    settings = settings.model_copy(update={"model_refresh_seconds": 0})
    predictions = PredictionLog(database[settings.predictions_collection])
    if create_indexes:
        predictions.ensure_indexes()
    runs = MonitoringRuns(database[settings.monitoring_collection])
    client = TestClient(
        create_app(settings, ModelProvider.from_registry(settings), predictions, runs)
    )

    _, production = load_processed(settings.processed_dir)
    steps: list[DemoStep] = []
    for period in sorted(production[PERIOD].unique()):
        replayed = replay_period(client, production[production[PERIOD] == period], period)
        champion = _champion(settings)
        reference = registry.load_reference(settings, champion)
        check = run_check(settings, predictions, runs, champion, reference)
        outcome = None
        if check.retrain:
            outcome = retrain(settings, predictions, champion, trigger="; ".join(check.reasons))
        steps.append(DemoStep(replayed, check, outcome))
    return steps


def results_table(steps: list[DemoStep], frozen: pd.DataFrame) -> pd.DataFrame:
    """One row per month: monitored system vs the frozen first model."""
    frozen = frozen.set_index(PERIOD)
    rows = []
    for step in steps:
        period = step.replayed.period
        metrics = step.replayed.metrics
        drift = step.check.drift
        rows.append(
            {
                "month": period,
                "rows": step.replayed.rows,
                "actual rate": metrics["actual_rate"],
                "served": "v" + ",".join(step.replayed.model_versions),
                "mean score": metrics["mean_score"],
                "ROC AUC": metrics["roc_auc"],
                "frozen v1 AUC": frozen.loc[period, "roc_auc"],
                "Brier": metrics["brier"],
                "frozen v1 Brier": frozen.loc[period, "brier"],
                "drift share": drift.drift_share if drift else float("nan"),
                "action": _action(step),
            }
        )
    return pd.DataFrame(rows)


def write_results(settings: Settings, steps: list[DemoStep]) -> pd.DataFrame:
    """Write reports/results.md comparing the monitored system with a frozen v1."""
    v1 = registry.get_version(settings, "1")
    _, production = load_processed(settings.processed_dir)
    frozen = evaluate_by_period(registry.load_pipeline(settings, v1), production)
    table = results_table(steps, frozen)

    weights = table["rows"]
    summary = pd.DataFrame(
        [
            {
                "system": name,
                "row-weighted ROC AUC": (table[auc] * weights).sum() / weights.sum(),
                "row-weighted Brier": (table[brier] * weights).sum() / weights.sum(),
            }
            for name, auc, brier in [
                ("Frozen v1 (no monitoring)", "frozen v1 AUC", "frozen v1 Brier"),
                ("Monitored, retrained on drift", "ROC AUC", "Brier"),
            ]
        ]
    )
    retrains = [s.retrain for s in steps if s.retrain and s.retrain.challenger_version]
    write_markdown(
        settings.reports_dir / "results.md",
        [
            "# Results: monitored model vs frozen model",
            "Generated by `make demo`. Each production month is scored through the API, the "
            "outcomes are fed back, the monitor runs, and a retrain happens if it recommends "
            "one. ROC AUC and Brier are measured on that month's traffic with the model that "
            "actually served it, next to the frozen first model on the same rows.",
            "## Summary",
            markdown_table(summary),
            f"Retrains: {len(retrains)}. Promotions: {sum(r.promoted for r in retrains)}.",
            "## Month by month",
            markdown_table(table),
            "## Retrain decisions",
            "\n".join(f"- {s.replayed.period}: {s.retrain.message}" for s in steps if s.retrain)
            or "None",
        ],
    )
    return table


def _champion(settings: Settings) -> registry.RegisteredVersion:
    champion = registry.get_by_alias(settings, settings.champion_alias)
    if champion is None:
        raise SystemExit("No champion registered. Run `make train` first.")
    return champion


def _action(step: DemoStep) -> str:
    if step.retrain is None:
        return "waiting for labels" if any("Waiting" in r for r in step.check.reasons) else "none"
    if step.retrain.challenger_version is None:
        return "retrain skipped"
    verdict = "promoted" if step.retrain.promoted else "rejected"
    return f"retrained v{step.retrain.challenger_version} ({verdict})"


def live_database(settings: Settings) -> Database[dict[str, Any]]:
    return connect(settings)
