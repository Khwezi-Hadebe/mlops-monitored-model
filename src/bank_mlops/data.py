"""Clean the raw bank marketing data and split it in time into reference and production periods.

The source rows are in call order from May 2008 to November 2010 but carry only a month name,
not a year. Because the order is chronological, the year can be rebuilt by counting how often
the month number goes backwards (for example Dec 2008 followed by Mar 2009).
"""

from pathlib import Path

import pandas as pd

TARGET = "subscribed"
PERIOD = "period"

CATEGORICAL_FEATURES: list[str] = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
NUMERIC_FEATURES: list[str] = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]
FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# `duration` is the length of the call, only known after the call ends, so using it would leak
# the outcome into the prediction. The UCI documentation itself recommends dropping it.
LEAKY_COLUMNS = ["duration"]
FIRST_YEAR = 2008
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_NUMBER = {name: number for number, name in enumerate(MONTHS, start=1)}

REFERENCE_FILE = "reference.parquet"
PRODUCTION_FILE = "production.parquet"


class DataValidationError(ValueError):
    """Raised when the cleaned data breaks an expectation the model relies on."""


def load_raw(csv_path: Path) -> pd.DataFrame:
    """Read the semicolon-separated UCI file."""
    return pd.read_csv(csv_path, sep=";")


def add_period(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `period` column (YYYY-MM) rebuilt from the chronological row order."""
    month_number = df["month"].map(MONTH_NUMBER)
    if month_number.isna().any():
        raise DataValidationError("Unknown month names in the data")
    year = FIRST_YEAR + (month_number.diff() < 0).cumsum()
    period = year.astype(str) + "-" + month_number.astype(int).astype(str).str.zfill(2)
    return df.assign(**{PERIOD: period})


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case, drop leaky columns, encode the target and add the period."""
    df = raw.rename(columns=lambda name: name.replace(".", "_"))
    df = df.drop(columns=LEAKY_COLUMNS)
    df[TARGET] = (df.pop("y") == "yes").astype(int)
    df = add_period(df)
    validate(df)
    return df[[*FEATURES, TARGET, PERIOD]]


def validate(df: pd.DataFrame) -> None:
    """Check the columns, types and values that training and serving depend on."""
    missing = sorted({*FEATURES, TARGET, PERIOD} - set(df.columns))
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    if df[FEATURES].isna().any().any():
        raise DataValidationError("Null values in feature columns")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise DataValidationError("Target must be 0 or 1")
    non_numeric = [c for c in NUMERIC_FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise DataValidationError(f"Non-numeric values in {non_numeric}")


def split_by_period(df: pd.DataFrame, reference_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into reference rows (period <= reference_end) and later production rows."""
    is_reference = df[PERIOD] <= reference_end
    return df[is_reference].reset_index(drop=True), df[~is_reference].reset_index(drop=True)


def prepare(csv_path: Path, processed_dir: Path, reference_end: str) -> tuple[Path, Path]:
    """Clean the raw CSV and write reference and production parquet files."""
    reference, production = split_by_period(clean(load_raw(csv_path)), reference_end)
    if reference.empty or production.empty:
        raise DataValidationError(f"Split at {reference_end} left an empty side")
    processed_dir.mkdir(parents=True, exist_ok=True)
    reference_path = processed_dir / REFERENCE_FILE
    production_path = processed_dir / PRODUCTION_FILE
    reference.to_parquet(reference_path, index=False)
    production.to_parquet(production_path, index=False)
    return reference_path, production_path


def load_processed(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the reference and production frames written by `prepare`."""
    reference_path = processed_dir / REFERENCE_FILE
    if not reference_path.exists():
        raise FileNotFoundError(f"{reference_path} not found. Run `make data` first.")
    return pd.read_parquet(reference_path), pd.read_parquet(processed_dir / PRODUCTION_FILE)


def summarise_by_period(df: pd.DataFrame) -> pd.DataFrame:
    """Rows, subscription rate and the main macro indicators per period."""
    return (
        df.groupby(PERIOD)
        .agg(
            rows=(TARGET, "size"),
            subscribe_rate=(TARGET, "mean"),
            euribor3m=("euribor3m", "mean"),
            nr_employed=("nr_employed", "mean"),
        )
        .round(3)
        .reset_index()
    )
