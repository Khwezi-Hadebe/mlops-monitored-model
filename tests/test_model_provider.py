from bank_mlops.api.model_provider import LoadedModel, ModelProvider
from bank_mlops.registry import RegisteredVersion


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_provider(
    champions: list[RegisteredVersion | None], loaded: LoadedModel, clock: FakeClock
) -> tuple[ModelProvider, list[str]]:
    loads: list[str] = []

    def resolve() -> RegisteredVersion | None:
        return champions[0]

    def load(version: RegisteredVersion) -> LoadedModel:
        loads.append(version.version)
        return LoadedModel(version, loaded.pipeline, {})

    return ModelProvider(resolve, load, refresh_seconds=60, clock=clock), loads


def test_loads_once_and_reloads_after_promotion(loaded_model: LoadedModel) -> None:
    clock = FakeClock()
    v1 = RegisteredVersion("m", "1", "r1", {})
    champions: list[RegisteredVersion | None] = [v1]
    provider, loads = make_provider(champions, loaded_model, clock)

    assert provider.current() is not None
    champions[0] = RegisteredVersion("m", "2", "r2", {})
    clock.now = 30
    current = provider.current()
    assert current is not None and current.version.version == "1"  # not due for a refresh yet

    clock.now = 61
    current = provider.current()
    assert current is not None and current.version.version == "2"
    assert loads == ["1", "2"]


def test_no_champion_returns_none(loaded_model: LoadedModel) -> None:
    provider, _ = make_provider([None], loaded_model, FakeClock())
    assert provider.current() is None


def test_registry_errors_keep_the_current_model(loaded_model: LoadedModel) -> None:
    clock = FakeClock()
    calls = {"n": 0}

    def resolve() -> RegisteredVersion | None:
        calls["n"] += 1
        if calls["n"] > 1:
            raise ConnectionError("registry down")
        return loaded_model.version

    provider = ModelProvider(resolve, lambda v: loaded_model, refresh_seconds=0, clock=clock)
    assert provider.current() is loaded_model
    assert provider.current() is loaded_model
