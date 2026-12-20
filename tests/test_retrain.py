import pandas as pd

from bank_mlops import registry, train
from bank_mlops.config import Settings
from bank_mlops.monitor import TRAINED_UNTIL_TAG, trained_until
from bank_mlops.retrain import retrain, should_promote
from bank_mlops.storage import PredictionLog
from tests.factories import make_frame, records


def log_labelled(prediction_log: PredictionLog, df: pd.DataFrame) -> None:
    ids = prediction_log.log(records(df), [0.05] * len(df), model_version="1", threshold=0.5)
    prediction_log.record_outcomes(dict(zip(ids, df["subscribed"].astype(int), strict=True)))


def test_should_promote_compares_roc_auc_with_a_margin() -> None:
    assert should_promote({"roc_auc": 0.60}, {"roc_auc": 0.70}, min_gain=0.05)
    assert not should_promote({"roc_auc": 0.60}, {"roc_auc": 0.62}, min_gain=0.05)
    assert not should_promote({"roc_auc": 0.60}, {"roc_auc": float("nan")}, min_gain=0.0)


def test_retrain_waits_for_enough_new_labels(
    settings: Settings,
    prepared_data: tuple[pd.DataFrame, pd.DataFrame],
    prediction_log: PredictionLog,
) -> None:
    champion = train.train_initial(settings)
    log_labelled(prediction_log, make_frame(n=20, euribor=1.0))
    outcome = retrain(settings, prediction_log, champion, trigger="test")
    assert outcome.challenger_version is None
    assert not outcome.promoted
    assert "Only 20 new labelled rows" in outcome.message


def test_retrain_registers_a_challenger_and_promotes_only_if_better(
    settings: Settings,
    prepared_data: tuple[pd.DataFrame, pd.DataFrame],
    prediction_log: PredictionLog,
) -> None:
    settings.min_new_labels_for_retrain = 100
    champion = train.train_initial(settings)
    log_labelled(prediction_log, make_frame(n=400, seed=9, euribor=1.0))

    outcome = retrain(settings, prediction_log, champion, trigger="Input drift")

    assert outcome.challenger_version == "2"
    challenger = registry.get_by_alias(settings, settings.challenger_alias)
    assert challenger is not None and challenger.version == "2"
    assert challenger.tags["parent_version"] == "1"
    assert challenger.tags["trigger"] == "Input drift"
    assert trained_until(challenger) is not None
    assert TRAINED_UNTIL_TAG in challenger.tags

    current = registry.get_by_alias(settings, settings.champion_alias)
    assert current is not None
    assert current.version == ("2" if outcome.promoted else "1")
    assert outcome.promoted == should_promote(
        outcome.champion_metrics, outcome.challenger_metrics, settings.min_promotion_gain
    )

    # The challenger learnt from the reference rows plus 80% of the new rows.
    reference = registry.load_reference(settings, challenger)
    assert len(reference) == 480 + 320
