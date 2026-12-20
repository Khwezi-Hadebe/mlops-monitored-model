"""Retrain a challenger on recent labelled traffic and promote it only if it beats the champion.

Training data: the champion's own training rows plus every labelled prediction logged since,
capped to the most recent `retrain_window_rows` so the oldest regime gradually ages out.
The newest 20% of the new labelled rows are held back and both models are scored on them.
That holdout is the fairest test available: it is the traffic the next model will look like.
"""

import logging
from dataclasses import dataclass

import pandas as pd

from bank_mlops import registry
from bank_mlops.config import Settings
from bank_mlops.data import FEATURES, TARGET
from bank_mlops.model import Metrics, evaluate, fit_and_evaluate, predict_proba, time_ordered_split
from bank_mlops.monitor import TRAINED_UNTIL_TAG, trained_until
from bank_mlops.registry import RegisteredVersion
from bank_mlops.storage import PredictionLog

log = logging.getLogger(__name__)

HOLDOUT_FRACTION = 0.2
PROMOTION_METRIC = "roc_auc"


@dataclass(frozen=True)
class RetrainOutcome:
    champion_version: str
    challenger_version: str | None
    champion_metrics: Metrics
    challenger_metrics: Metrics
    promoted: bool
    message: str


def should_promote(champion: Metrics, challenger: Metrics, min_gain: float) -> bool:
    """Promote when the challenger ranks clients better on the recent holdout."""
    return challenger[PROMOTION_METRIC] >= champion[PROMOTION_METRIC] + min_gain


def retrain(
    settings: Settings, predictions: PredictionLog, champion: RegisteredVersion, trigger: str
) -> RetrainOutcome:
    """Train, register and compare a challenger; move the champion alias if it wins."""
    new_rows = predictions.labelled(after=trained_until(champion))
    if len(new_rows) < settings.min_new_labels_for_retrain:
        message = f"Only {len(new_rows)} new labelled rows; nothing to retrain on yet"
        log.info(message)
        return RetrainOutcome(champion.version, None, {}, {}, False, message)

    new_train, holdout = time_ordered_split(new_rows, HOLDOUT_FRACTION)
    reference = registry.load_reference(settings, champion)
    training_rows = pd.concat(
        [reference[[*FEATURES, TARGET]], new_train[[*FEATURES, TARGET]]], ignore_index=True
    ).tail(settings.retrain_window_rows)
    training_rows[TARGET] = training_rows[TARGET].astype(int)
    holdout = holdout.assign(**{TARGET: holdout[TARGET].astype(int)})

    challenger = fit_and_evaluate(training_rows, holdout, settings.random_seed)
    champion_pipeline = registry.load_pipeline(settings, champion)
    champion_metrics = evaluate(holdout[TARGET], predict_proba(champion_pipeline, holdout))

    version = registry.register(
        settings,
        challenger,
        run_name=f"retrain-from-v{champion.version}",
        tags={
            "trigger": trigger,
            "parent_version": champion.version,
            TRAINED_UNTIL_TAG: new_train["logged_at"].max().isoformat(),
            "new_labelled_rows": str(len(new_train)),
        },
        extra_metrics={f"champion_{k}": v for k, v in champion_metrics.items()},
    )
    registry.set_alias(settings, settings.challenger_alias, version.version)

    promoted = should_promote(
        champion_metrics, challenger.holdout_metrics, settings.min_promotion_gain
    )
    if promoted:
        registry.set_alias(settings, settings.champion_alias, version.version)
    message = (
        f"Challenger v{version.version} {PROMOTION_METRIC} "
        f"{challenger.holdout_metrics[PROMOTION_METRIC]:.3f} vs champion v{champion.version} "
        f"{champion_metrics[PROMOTION_METRIC]:.3f}: {'promoted' if promoted else 'kept champion'}"
    )
    log.info(message)
    return RetrainOutcome(
        champion.version,
        version.version,
        champion_metrics,
        challenger.holdout_metrics,
        promoted,
        message,
    )
