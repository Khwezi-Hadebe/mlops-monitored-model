"""Train the first model on the reference period and register it as the champion."""

import logging

import pandas as pd

from bank_mlops import registry
from bank_mlops.config import Settings
from bank_mlops.data import load_processed
from bank_mlops.model import evaluate_by_period, fit_and_evaluate, time_ordered_split
from bank_mlops.registry import RegisteredVersion

log = logging.getLogger(__name__)

HOLDOUT_FRACTION = 0.2


def train_initial(settings: Settings) -> RegisteredVersion:
    """Fit on the reference period, register the version and make it champion if none exists.

    An existing champion is never replaced here: replacing it is the retrain job's decision,
    which needs evidence that the new version is better.
    """
    reference, _ = load_processed(settings.processed_dir)
    train, holdout = time_ordered_split(reference, HOLDOUT_FRACTION)
    trained = fit_and_evaluate(train, holdout, settings.random_seed)
    log.info("Holdout metrics: %s", {k: round(v, 3) for k, v in trained.holdout_metrics.items()})

    version = registry.register(
        settings,
        trained,
        run_name="initial-training",
        tags={
            "trigger": "initial",
            "train_periods": _period_range(train),
        },
    )
    if registry.get_by_alias(settings, settings.champion_alias) is None:
        registry.set_alias(settings, settings.champion_alias, version.version)
    return version


def backtest_champion(settings: Settings) -> pd.DataFrame:
    """Score the current champion on every production period, as if it were never retrained."""
    champion = registry.get_by_alias(settings, settings.champion_alias)
    if champion is None:
        raise RuntimeError("No champion registered yet. Run `make train` first.")
    _, production = load_processed(settings.processed_dir)
    return evaluate_by_period(registry.load_pipeline(settings, champion), production)


def _period_range(df: pd.DataFrame) -> str:
    return f"{df['period'].min()}..{df['period'].max()}"
