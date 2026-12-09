"""Tests of `PipelineService`: order of the steps, training policy, stop at the first failure.

The three step services are replaced by stubs that record their calls; what each step does is tested in its own
service tests, and the CLIs over the real steps in `tests/cli/test_orchestration_behaviour.py`.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from energy_forecast.domain.errors import (
    DataLoadError,
    ExternalServiceError,
    InsufficientHistoryError,
    PipelineAlreadyRunningError,
)
from energy_forecast.services.pipeline import PipelineService
from tests.fakes import FakeModelStore

INGESTION_REPORT = object()
TRAINING_RESULT = object()
FORECAST = object()


class StubSteps:
    """Stands in for `IngestionService`, `TrainingService` and `ForecastService` at once; `fail` makes a step raise."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.fail: dict[str, Exception] = {}

    def _step(self, name: str, result, **kwargs):
        self.calls.append((name, kwargs))
        if name in self.fail:
            raise self.fail[name]
        return result

    def run(self):
        return self._step("ingest", INGESTION_REPORT)

    def train(self, tune: bool = False):
        return self._step("train", TRAINING_RESULT, tune=tune)

    def forecast(self, origin=None, explain: bool = True, weather=None):
        return self._step("forecast", FORECAST, origin=origin, explain=explain, weather=weather)


class StoreWithModel(FakeModelStore):
    def exists(self) -> bool:
        return True


@pytest.fixture
def steps():
    return StubSteps()


def make_service(steps, model_exists: bool = False) -> PipelineService:
    store = StoreWithModel() if model_exists else FakeModelStore()
    return PipelineService(ingestion=steps, training=steps, forecasting=steps, model_store=store)


def step_names(steps):
    return [name for name, _ in steps.calls]


def test_default_run_ingests_trains_and_forecasts_with_explanation(steps):
    result = make_service(steps).run()

    assert steps.calls == [("ingest", {}), ("train", {"tune": False}), ("forecast", {"origin": None, "explain": True,
                                                                                   "weather": None})]
    assert (result.ingestion, result.training, result.forecast) == (INGESTION_REPORT, TRAINING_RESULT, FORECAST)


@pytest.mark.parametrize(
    ("train", "model_exists", "expected"),
    [
        ("auto", False, ["ingest", "train", "forecast"]),
        ("auto", True, ["ingest", "forecast"]),
        ("always", True, ["ingest", "train", "forecast"]),
        ("never", False, ["ingest", "forecast"]),
    ],
)
def test_training_policy(steps, train, model_exists, expected):
    result = make_service(steps, model_exists=model_exists).run(train=train)

    assert step_names(steps) == expected
    assert (result.training is None) == ("train" not in expected)


def test_unknown_training_policy_is_rejected_before_any_step(steps):
    service = make_service(steps)

    with pytest.raises(ValueError, match="sometimes"):
        service.run(train="sometimes")

    assert steps.calls == []


def test_without_forecast_it_stops_after_training(steps):
    result = make_service(steps).run(forecast=False)

    assert step_names(steps) == ["ingest", "train"]
    assert result.forecast is None


def test_no_explain_is_passed_to_the_forecast(steps):
    make_service(steps).run(explain=False)

    assert steps.calls[-1] == ("forecast", {"origin": None, "explain": False, "weather": None})


def test_provided_weather_is_passed_to_the_forecast(steps):
    weather = object()

    make_service(steps).run(weather=weather)

    assert steps.calls[-1][1]["weather"] is weather


def test_a_second_run_while_one_is_in_progress_is_rejected_without_running_anything(steps):
    service = make_service(steps)
    inside, release = threading.Event(), threading.Event()
    real_ingest = steps.run

    def slow_ingest():
        inside.set()
        release.wait(timeout=5)
        return real_ingest()

    steps.run = slow_ingest
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(service.run)
        assert inside.wait(timeout=5)

        with pytest.raises(PipelineAlreadyRunningError):
            service.run()

        release.set()
        assert first.result(timeout=5).forecast is FORECAST
    assert step_names(steps) == ["ingest", "train", "forecast"]  # only the first run's steps


def test_the_lock_is_released_after_a_failure(steps):
    service = make_service(steps)
    steps.fail["ingest"] = DataLoadError("missing CSV")
    with pytest.raises(DataLoadError):
        service.run()

    del steps.fail["ingest"]
    assert service.run().forecast is FORECAST


@pytest.mark.parametrize(
    ("failing", "error", "ran"),
    [
        ("ingest", DataLoadError("missing CSV"), ["ingest"]),
        ("train", InsufficientHistoryError("too short"), ["ingest", "train"]),
        ("forecast", ExternalServiceError("Open-Meteo down"), ["ingest", "train", "forecast"]),
    ],
)
def test_the_first_failing_step_stops_the_run_and_its_error_is_raised_unchanged(steps, failing, error, ran):
    steps.fail[failing] = error
    service = make_service(steps)

    with pytest.raises(type(error)) as raised:
        service.run()

    assert raised.value is error  # the caller maps the original error to an exit code / HTTP status
    assert step_names(steps) == ran
