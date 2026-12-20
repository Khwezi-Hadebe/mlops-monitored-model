from pathlib import Path

from bank_mlops.drift import CALENDAR_COLUMNS, MONITORED_COLUMNS, run_drift_report, save_html
from tests.factories import make_frame


def test_same_population_shows_little_drift() -> None:
    reference = make_frame(n=800, seed=1)
    current = make_frame(n=300, seed=2)
    result, _ = run_drift_report(reference, current, drift_share=0.3)
    assert result.drift_share < 0.3
    assert set(result.column_scores) == set(MONITORED_COLUMNS)


def test_new_rate_regime_is_flagged() -> None:
    reference = make_frame(n=800, seed=1, euribor=4.9)
    current = make_frame(n=300, seed=2, euribor=1.0)
    result, _ = run_drift_report(reference, current, drift_share=0.3)
    assert "euribor3m" in result.drifted_columns
    assert "nr_employed" in result.drifted_columns
    assert result.current_rows == 300


def test_calendar_columns_are_not_monitored() -> None:
    assert not set(CALENDAR_COLUMNS) & set(MONITORED_COLUMNS)


def test_report_is_saved_as_html(tmp_path: Path) -> None:
    _, snapshot = run_drift_report(make_frame(300, seed=1), make_frame(300, seed=2), 0.3)
    path = save_html(snapshot, tmp_path / "drift" / "latest.html")
    assert path.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html")
