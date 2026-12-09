"""Behaviour of the orchestrating CLIs (`pipeline`, `bootstrap_data`) with the real steps.

Written as the safety net of the 4.2 refactor (orchestration moved from the CLIs into `PipelineService`): they only
look at what a user or a machine sees, the exit code, the files written and the runs recorded in `pipeline_runs`,
so they stay valid whatever the CLIs call inside. Open-Meteo is a fake; the AI provider is the mock.
"""

import json
from collections import Counter

import pytest

from energy_forecast import bootstrap
from energy_forecast.cli import EXIT_FAILURE, EXIT_INPUT_ERROR, EXIT_OK, bootstrap_data, pipeline
from energy_forecast.config import load_settings
from energy_forecast.domain.errors import ExternalServiceError
from energy_forecast.infrastructure.db import create_db_engine
from energy_forecast.infrastructure.repositories import SqlPipelineRunRepository
from tests.fakes import FakeWeatherForecastClient

pytestmark = pytest.mark.usefixtures("restore_root_logger")


def recorded_runs() -> Counter:
    """`(kind, status)` of every run in `pipeline_runs` (a multiset: runs in the same instant have no order)."""
    engine = create_db_engine(load_settings().database_url)
    try:
        return Counter((run["kind"], run["status"]) for run in SqlPipelineRunRepository(engine).recent(limit=100))
    finally:
        engine.dispose()


def forecast_reports(cli_env) -> list:
    return sorted((cli_env / "reports").glob("forecast_*.json"))


@pytest.fixture
def dataset(cli_env, training_span_observations):
    """A dataset long enough to train (the default `DATASET_PATH` of `cli_env`)."""
    training_span_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    return cli_env


@pytest.fixture
def weather_down(monkeypatch):
    fake = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo is down"))
    monkeypatch.setattr(bootstrap, "OpenMeteoForecastClient", lambda: fake)
    return fake


# ---------------------------------------------------------------- pipeline


def test_pipeline_trains_once_then_only_ingests_and_forecasts(dataset, fast_hgb, fake_weather):
    assert pipeline.main([]) == EXIT_OK
    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("train", "ok"): 1, ("forecast", "ok"): 1})

    assert pipeline.main([]) == EXIT_OK
    assert recorded_runs() == Counter({("ingest", "ok"): 2, ("train", "ok"): 1, ("forecast", "ok"): 2})


def test_pipeline_train_always_retrains(dataset, fast_hgb, fake_weather):
    assert pipeline.main([]) == EXIT_OK
    assert pipeline.main(["--train", "always"]) == EXIT_OK

    assert recorded_runs()[("train", "ok")] == 2


def test_pipeline_no_explain_writes_a_report_without_explanation(dataset, fast_hgb, fake_weather):
    assert pipeline.main(["--no-explain"]) == EXIT_OK

    [report] = forecast_reports(dataset)
    assert json.loads(report.read_text(encoding="utf-8"))["explanation"] is None


def test_pipeline_missing_dataset_stops_at_ingest_with_exit_2(cli_env, fake_weather):
    assert pipeline.main([]) == EXIT_INPUT_ERROR

    assert recorded_runs() == Counter({("ingest", "error"): 1})
    assert fake_weather.origins == []


def test_pipeline_not_enough_history_stops_at_train_with_exit_2(cli_env, hourly_observations, fake_weather):
    hourly_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)

    assert pipeline.main([]) == EXIT_INPUT_ERROR

    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("train", "error"): 1})
    assert not forecast_reports(cli_env)


def test_pipeline_train_never_without_a_model_fails_at_forecast_with_exit_2(dataset, fake_weather):
    assert pipeline.main(["--train", "never"]) == EXIT_INPUT_ERROR

    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("forecast", "error"): 1})


def test_pipeline_weather_down_forecasts_with_last_weeks_weather(dataset, fast_hgb, weather_down):
    assert pipeline.main([]) == EXIT_OK

    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("train", "ok"): 1, ("forecast", "ok"): 1})
    [report] = forecast_reports(dataset)
    assert json.loads(report.read_text(encoding="utf-8"))["weather_source"] == "fallback"


@pytest.mark.usefixtures("no_weather_fallback")
def test_pipeline_weather_down_fails_at_forecast_with_exit_1(dataset, fast_hgb, weather_down):
    assert pipeline.main([]) == EXIT_FAILURE

    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("train", "ok"): 1, ("forecast", "error"): 1})
    assert not forecast_reports(dataset)


def test_pipeline_report_that_cannot_be_written_returns_exit_1(dataset, fast_hgb, fake_weather, monkeypatch):
    def unwritable(forecast, path):
        raise PermissionError(f"read-only folder: {path.parent}")

    monkeypatch.setattr(pipeline, "write_report", unwritable)

    assert pipeline.main([]) == EXIT_FAILURE  # logged and mapped, not a raw traceback


# ---------------------------------------------------------------- bootstrap_data


def test_bootstrap_trains_once_and_never_forecasts(dataset, fast_hgb, weather_down):
    # Open-Meteo down does not matter: bootstrap never calls it
    assert bootstrap_data.main([]) == EXIT_OK
    assert bootstrap_data.main([]) == EXIT_OK
    assert bootstrap_data.main(["--retrain"]) == EXIT_OK

    assert recorded_runs() == Counter({("ingest", "ok"): 3, ("train", "ok"): 2})
    assert weather_down.origins == []


def test_bootstrap_input_overrides_dataset_path(cli_env, training_span_observations, fast_hgb):
    other = cli_env / "other.csv"
    training_span_observations.to_csv(other, index=False)

    assert bootstrap_data.main(["--input", str(other)]) == EXIT_OK

    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("train", "ok"): 1})


def test_bootstrap_not_enough_history_stops_at_train_with_exit_2(cli_env, hourly_observations):
    hourly_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)

    assert bootstrap_data.main([]) == EXIT_INPUT_ERROR

    assert recorded_runs() == Counter({("ingest", "ok"): 1, ("train", "error"): 1})
