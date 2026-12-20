"""Keeps the API serving whichever version holds the champion alias.

The provider asks the registry at most every `refresh_seconds` which version is champion and
loads it only when that changes. A promotion made by the retrain job therefore reaches the API
without a restart, and a registry outage leaves the current model serving.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from sklearn.pipeline import Pipeline

from bank_mlops import registry
from bank_mlops.config import Settings
from bank_mlops.model import Metrics
from bank_mlops.registry import RegisteredVersion

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    version: RegisteredVersion
    pipeline: Pipeline
    holdout_metrics: Metrics


class ModelProvider:
    def __init__(
        self,
        resolve: Callable[[], RegisteredVersion | None],
        load: Callable[[RegisteredVersion], LoadedModel],
        refresh_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._resolve = resolve
        self._load = load
        self._refresh_seconds = refresh_seconds
        self._clock = clock
        self._loaded: LoadedModel | None = None
        self._last_check: float | None = None

    @classmethod
    def from_registry(cls, settings: Settings) -> "ModelProvider":
        return cls(
            resolve=lambda: registry.get_by_alias(settings, settings.champion_alias),
            load=lambda version: LoadedModel(
                version,
                registry.load_pipeline(settings, version),
                registry.holdout_metrics(settings, version),
            ),
            refresh_seconds=settings.model_refresh_seconds,
        )

    def current(self) -> LoadedModel | None:
        """The champion to serve, reloading it if the alias has moved since the last check."""
        now = self._clock()
        if self._last_check is None or now - self._last_check >= self._refresh_seconds:
            self._last_check = now
            self._refresh()
        return self._loaded

    def _refresh(self) -> None:
        try:
            champion = self._resolve()
            if champion is None:
                return
            if self._loaded is None or champion.version != self._loaded.version.version:
                self._loaded = self._load(champion)
                log.info("Now serving %s version %s", champion.name, champion.version)
        except Exception:
            # Keep serving the model already in memory; the next refresh will try again.
            log.exception("Could not refresh the champion from the registry")
