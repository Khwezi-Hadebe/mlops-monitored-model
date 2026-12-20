"""Synthetic rows shaped like the cleaned bank data, so tests need no download."""

from typing import Any

import numpy as np
import pandas as pd

from bank_mlops.data import CATEGORICAL_FEATURES, MONTHS, PERIOD, TARGET

CATEGORY_VALUES: dict[str, list[str]] = {
    "job": ["admin.", "blue-collar", "technician", "services"],
    "marital": ["married", "single", "divorced"],
    "education": ["high.school", "university.degree", "basic.9y"],
    "default": ["no", "unknown"],
    "housing": ["yes", "no"],
    "loan": ["yes", "no"],
    "contact": ["cellular", "telephone"],
    "month": MONTHS[4:8],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "poutcome": ["nonexistent", "failure", "success"],
}


def make_frame(
    n: int = 400, seed: int = 0, euribor: float = 4.9, period: str = "2008-06"
) -> pd.DataFrame:
    """Cleaned-looking rows where the target depends on a few features (so a model can learn)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.choice(CATEGORY_VALUES[c], size=n) for c in CATEGORICAL_FEATURES})
    df["age"] = rng.integers(18, 80, size=n)
    df["campaign"] = rng.integers(1, 10, size=n)
    df["pdays"] = rng.choice([999, 3, 6], size=n, p=[0.9, 0.05, 0.05])
    df["previous"] = rng.integers(0, 3, size=n)
    # Like the real data, macro indicators take one value per month, so a few values per regime.
    high_rates = euribor > 3
    df["emp_var_rate"] = rng.choice([1.1, 1.4] if high_rates else [-1.8, -2.9], size=n)
    df["cons_price_idx"] = rng.choice([93.994, 94.465] if high_rates else [92.893, 92.963], size=n)
    df["cons_conf_idx"] = rng.choice([-36.4, -41.8] if high_rates else [-46.2, -40.8], size=n)
    df["euribor3m"] = rng.choice([euribor, round(euribor + 0.05, 3)], size=n)
    df["nr_employed"] = rng.choice([5191.0, 5228.1] if high_rates else [5099.1, 5076.2], size=n)
    signal = (df["poutcome"] == "success") * 2.0 + (df["age"] > 60) * 1.0 - df["campaign"] * 0.2
    probability = 1 / (1 + np.exp(-(signal - 1.5 + (4.9 - euribor) * 0.4)))
    df[TARGET] = (rng.random(n) < probability).astype(int)
    df[PERIOD] = period
    return df


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as plain dicts, the shape the API and the prediction log receive."""
    return [{str(k): v for k, v in row.items()} for row in df.to_dict(orient="records")]
