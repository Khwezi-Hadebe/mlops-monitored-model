"""The model itself: a scikit-learn pipeline, a time-ordered split and the evaluation metrics.

Kept deliberately plain (one-hot encoding plus gradient-boosted trees) because the point of the
project is what happens around the model after it ships, not squeezing out the last 0.01 AUC.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from bank_mlops.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, PERIOD, TARGET

Metrics = dict[str, float]


@dataclass(frozen=True)
class TrainedModel:
    """A fitted pipeline, the rows it learnt from and its scores on unseen later rows."""

    pipeline: Pipeline
    train: pd.DataFrame
    holdout_metrics: Metrics


def build_pipeline(seed: int) -> Pipeline:
    """One-hot encode categoricals (ignoring unseen values in production) and fit boosted trees."""
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    classifier = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=seed,
    )
    return Pipeline([("encode", encoder), ("classify", classifier)])


def time_ordered_split(
    df: pd.DataFrame, holdout_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep row order and hold out the most recent rows, so evaluation never looks back in time."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    cut = int(len(df) * (1 - holdout_fraction))
    return df.iloc[:cut], df.iloc[cut:]


def predict_proba(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Probability of subscribing for each row."""
    return np.asarray(pipeline.predict_proba(df[FEATURES])[:, 1])


def evaluate(y_true: pd.Series, scores: np.ndarray) -> Metrics:
    """Ranking quality (ROC AUC, average precision), calibration (Brier) and base rates.

    ROC AUC and average precision are undefined when only one class is present, so they are
    returned as NaN rather than raising, which keeps monitoring of small batches simple.
    """
    both_classes = y_true.nunique() == 2
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else float("nan"),
        "average_precision": (
            float(average_precision_score(y_true, scores)) if both_classes else float("nan")
        ),
        "brier": float(brier_score_loss(y_true, scores)),
        "actual_rate": float(y_true.mean()),
        "mean_score": float(np.mean(scores)),
        "rows": float(len(y_true)),
    }


def fit_and_evaluate(train: pd.DataFrame, holdout: pd.DataFrame, seed: int) -> TrainedModel:
    """Fit on `train` and score on the later `holdout` rows."""
    pipeline = build_pipeline(seed).fit(train[FEATURES], train[TARGET])
    metrics = evaluate(holdout[TARGET], predict_proba(pipeline, holdout))
    return TrainedModel(pipeline=pipeline, train=train, holdout_metrics=metrics)


def evaluate_by_period(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Metrics for each period, used to show how a frozen model ages."""
    rows = []
    for period, group in df.groupby(PERIOD, sort=True):
        rows.append({PERIOD: period, **evaluate(group[TARGET], predict_proba(pipeline, group))})
    return pd.DataFrame(rows)


def json_safe(metrics: Metrics) -> dict[str, float | None]:
    """Replace NaN with None so metrics can be stored in MongoDB and returned as JSON."""
    return {k: (None if math.isnan(v) else round(v, 4)) for k, v in metrics.items()}
