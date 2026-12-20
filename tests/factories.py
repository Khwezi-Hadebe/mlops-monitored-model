"""Synthetic rows shaped like the cleaned bank data, so tests need no download."""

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
    df["emp_var_rate"] = rng.normal(1.1 if euribor > 3 else -1.8, 0.3, size=n)
    df["cons_price_idx"] = rng.normal(93.9, 0.4, size=n)
    df["cons_conf_idx"] = rng.normal(-40, 4, size=n)
    df["euribor3m"] = rng.normal(euribor, 0.1, size=n)
    df["nr_employed"] = rng.normal(5200 if euribor > 3 else 5050, 15, size=n)
    signal = (df["poutcome"] == "success") * 2.0 + (df["age"] > 60) * 1.0 - df["campaign"] * 0.2
    probability = 1 / (1 + np.exp(-(signal - 1.5 + (4.9 - euribor) * 0.4)))
    df[TARGET] = (rng.random(n) < probability).astype(int)
    df[PERIOD] = period
    return df
