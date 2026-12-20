import pandas as pd

from bank_mlops import registry, train
from bank_mlops.config import Settings
from bank_mlops.data import FEATURES


def test_initial_training_registers_a_champion(
    settings: Settings, prepared_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    version = train.train_initial(settings)
    champion = registry.get_by_alias(settings, settings.champion_alias)
    assert champion is not None
    assert champion.version == version.version == "1"
    assert champion.tags["trigger"] == "initial"
    assert champion.tags["train_periods"] == "2008-06..2008-06"


def test_a_second_training_run_does_not_replace_the_champion(
    settings: Settings, prepared_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    train.train_initial(settings)
    second = train.train_initial(settings)
    champion = registry.get_by_alias(settings, settings.champion_alias)
    assert second.version == "2"
    assert champion is not None and champion.version == "1"


def test_registered_version_round_trips_model_reference_and_metrics(
    settings: Settings, prepared_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    reference, _ = prepared_data
    version = train.train_initial(settings)

    pipeline = registry.load_pipeline(settings, version)
    assert pipeline.predict_proba(reference[FEATURES].head(4)).shape == (4, 2)

    stored = registry.load_reference(settings, version)
    assert len(stored) == int(len(reference) * 0.8)

    metrics = registry.holdout_metrics(settings, version)
    assert 0 <= metrics["roc_auc"] <= 1


def test_missing_alias_returns_none(settings: Settings) -> None:
    assert registry.get_by_alias(settings, "champion") is None


def test_backtest_scores_every_production_period(
    settings: Settings, prepared_data: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    train.train_initial(settings)
    table = train.backtest_champion(settings)
    assert table["period"].tolist() == ["2009-04", "2009-05"]
