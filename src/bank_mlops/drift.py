"""Input drift between a model's training rows and recent traffic, measured with Evidently.

Choices that matter, all learnt from running it on this data:

* Most columns here take only a handful of distinct values. The five macro indicators hold one
  value per month and `pdays` is 999 for nearly everyone. Distance measures for continuous data
  (normed Wasserstein, PSI with quantile bins) over-react to such columns: a random sample of
  the training rows already looked "drifted". Treating them as categories and using
  Jensen-Shannon distance fixed that (a training sample now shows no drift at all).
* `month` and `day_of_week` are left out. They change by design from one window to the next,
  so they would always look drifted without telling us anything.
* All columns use a distance with one threshold (0.1), so "drifted" means the same everywhere.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset

from bank_mlops.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

CONTINUOUS_COLUMNS = ["age", "campaign"]
CALENDAR_COLUMNS = ["month", "day_of_week"]
DISCRETE_COLUMNS = [
    c
    for c in [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    if c not in CONTINUOUS_COLUMNS and c not in CALENDAR_COLUMNS
]
MONITORED_COLUMNS = CONTINUOUS_COLUMNS + DISCRETE_COLUMNS
COLUMN_THRESHOLD = 0.1


@dataclass(frozen=True)
class DriftResult:
    """Summary of one drift check, small enough to store in MongoDB and show on the dashboard."""

    drift_share: float
    drifted_columns: list[str]
    column_scores: dict[str, float]
    reference_rows: int
    current_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, drift_share: float
) -> tuple[DriftResult, Snapshot]:
    """Compare `current` with `reference` column by column. Returns a summary and the report."""
    definition = DataDefinition(
        numerical_columns=CONTINUOUS_COLUMNS, categorical_columns=DISCRETE_COLUMNS
    )
    preset = DataDriftPreset(
        drift_share=drift_share,
        num_method="wasserstein",
        cat_method="jensenshannon",
        threshold=COLUMN_THRESHOLD,
    )
    snapshot = Report([preset]).run(
        current_data=Dataset.from_pandas(_prepare(current), data_definition=definition),
        reference_data=Dataset.from_pandas(_prepare(reference), data_definition=definition),
    )
    return _summarise(snapshot.dict(), len(reference), len(current)), snapshot


def save_html(snapshot: Snapshot, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return path


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Keep monitored columns; discrete numbers become strings, compared as categories."""
    out = df[MONITORED_COLUMNS].copy()
    out[DISCRETE_COLUMNS] = out[DISCRETE_COLUMNS].astype(str)
    return out


def _summarise(report: dict[str, Any], reference_rows: int, current_rows: int) -> DriftResult:
    """Pull per-column drift scores out of Evidently's snapshot dictionary."""
    scores: dict[str, float] = {}
    for metric in report["metrics"]:
        config = metric["config"]
        if config["type"].endswith("ValueDrift"):
            scores[config["column"]] = round(float(metric["value"]), 4)
    drifted = sorted(column for column, score in scores.items() if score >= COLUMN_THRESHOLD)
    share = len(drifted) / len(scores) if scores else 0.0
    return DriftResult(
        drift_share=round(share, 4),
        drifted_columns=drifted,
        column_scores=scores,
        reference_rows=reference_rows,
        current_rows=current_rows,
    )
