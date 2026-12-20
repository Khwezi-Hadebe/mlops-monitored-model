from pathlib import Path

import pandas as pd
import pytest

from bank_mlops import data
from tests.factories import make_frame


def raw_rows(months: list[str]) -> pd.DataFrame:
    """Rows in the raw UCI layout (dotted names, `duration`, yes/no target)."""
    cleaned = make_frame(n=len(months)).drop(columns=[data.PERIOD])
    raw = cleaned.rename(
        columns={
            "emp_var_rate": "emp.var.rate",
            "cons_price_idx": "cons.price.idx",
            "cons_conf_idx": "cons.conf.idx",
            "nr_employed": "nr.employed",
        }
    )
    raw["month"] = months
    raw["duration"] = 120
    raw["y"] = raw.pop(data.TARGET).map({1: "yes", 0: "no"})
    return raw


def test_period_is_rebuilt_from_row_order() -> None:
    df = data.add_period(pd.DataFrame({"month": ["may", "dec", "mar", "nov", "apr"]}))
    assert df[data.PERIOD].tolist() == ["2008-05", "2008-12", "2009-03", "2009-11", "2010-04"]


def test_clean_drops_leaky_duration_and_encodes_target() -> None:
    cleaned = data.clean(raw_rows(["may", "jun", "jun", "mar"]))
    assert "duration" not in cleaned.columns
    assert set(cleaned[data.TARGET].unique()) <= {0, 1}
    assert cleaned.columns.tolist() == [*data.FEATURES, data.TARGET, data.PERIOD]


def test_validate_rejects_nulls() -> None:
    df = make_frame(n=10)
    df.loc[0, "age"] = None
    with pytest.raises(data.DataValidationError, match="Null"):
        data.validate(df)


def test_validate_rejects_missing_columns() -> None:
    with pytest.raises(data.DataValidationError, match="euribor3m"):
        data.validate(make_frame(n=5).drop(columns=["euribor3m"]))


def test_split_by_period_is_inclusive_of_reference_end() -> None:
    df = pd.concat(
        [make_frame(5, period="2008-12"), make_frame(5, period="2009-03")], ignore_index=True
    )
    reference, production = data.split_by_period(df, "2008-12")
    assert reference[data.PERIOD].unique().tolist() == ["2008-12"]
    assert production[data.PERIOD].unique().tolist() == ["2009-03"]


def test_prepare_writes_both_files(tmp_path: Path) -> None:
    csv_path = tmp_path / "raw.csv"
    raw_rows(["may", "jun", "dec", "mar", "apr"]).to_csv(csv_path, sep=";", index=False)
    reference_path, production_path = data.prepare(csv_path, tmp_path / "out", "2008-12")
    reference, production = data.load_processed(tmp_path / "out")
    assert len(reference) == 3
    assert len(production) == 2
    assert reference_path.exists() and production_path.exists()


def test_load_processed_explains_missing_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        data.load_processed(tmp_path)
