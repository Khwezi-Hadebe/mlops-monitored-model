import math

import numpy as np
import pandas as pd
import pytest

from bank_mlops.data import PERIOD, TARGET
from bank_mlops.model import (
    evaluate,
    evaluate_by_period,
    fit_and_evaluate,
    predict_proba,
    time_ordered_split,
)
from tests.factories import make_frame


def test_time_ordered_split_holds_out_the_latest_rows() -> None:
    df = pd.DataFrame({"x": range(10)})
    train, holdout = time_ordered_split(df, 0.3)
    assert train["x"].tolist() == list(range(7))
    assert holdout["x"].tolist() == [7, 8, 9]


def test_time_ordered_split_rejects_bad_fraction() -> None:
    with pytest.raises(ValueError):
        time_ordered_split(pd.DataFrame({"x": [1]}), 1.0)


def test_evaluate_returns_nan_auc_for_a_single_class() -> None:
    metrics = evaluate(pd.Series([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert math.isnan(metrics["roc_auc"])
    assert metrics["actual_rate"] == 0
    assert metrics["brier"] == pytest.approx((0.01 + 0.04 + 0.09) / 3)


def test_model_learns_the_synthetic_signal() -> None:
    df = make_frame(n=1500, seed=4)
    train, holdout = time_ordered_split(df, 0.3)
    trained = fit_and_evaluate(train, holdout, seed=0)
    assert trained.holdout_metrics["roc_auc"] > 0.65
    scores = predict_proba(trained.pipeline, holdout)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_unseen_categories_in_production_do_not_break_scoring() -> None:
    df = make_frame(n=300, seed=5)
    trained = fit_and_evaluate(df, df, seed=0)
    new_rows = df.head(3).assign(job="astronaut", month="mar")
    assert len(predict_proba(trained.pipeline, new_rows)) == 3


def test_evaluate_by_period_has_one_row_per_period() -> None:
    df = pd.concat([make_frame(200, period="2009-03"), make_frame(200, period="2009-04")])
    trained = fit_and_evaluate(df, df, seed=0)
    table = evaluate_by_period(trained.pipeline, df)
    assert table[PERIOD].tolist() == ["2009-03", "2009-04"]
    assert table["rows"].tolist() == [200, 200]
    assert TARGET not in table.columns
