"""Smoke tests of the CLIs (exit codes), with `tmp_path` and `AI_PROVIDER=mock`."""

import json
from datetime import datetime, timezone

import pytest

from energy_forecast import bootstrap, config
from energy_forecast.cli import EXIT_FAILURE, EXIT_INPUT_ERROR, EXIT_OK
from energy_forecast.cli import forecast, ingest, train
from energy_forecast.config import load_settings
from energy_forecast.domain.errors import ExternalServiceError, OriginOutOfRangeError
from energy_forecast.domain.schema import HORIZON_HOURS
from energy_forecast.infrastructure.db import create_db_engine
from energy_forecast.infrastructure.repositories import (
    SqlObservationRepository,
    SqlPipelineRunRepository,
    SqlPredictionRepository,
    SqlRejectedObservationRepository,
)
from tests.fakes import FailingAIClient, FakeWeatherForecastClient

pytestmark = pytest.mark.usefixtures("restore_root_logger")


def stored_observations():
    engine = create_db_engine(load_settings().database_url)
    try:
        return SqlObservationRepository(engine).range()
    finally:
        engine.dispose()


# ---------------------------------------------------------------- ingest


def test_ingest_parse_args_defaults():
    args = ingest.parse_args([])

    assert args.input is None
    assert args.log_file is None
    assert args.verbose is False


def test_ingest_happy_path_is_idempotent(cli_env, hourly_observations):
    hourly_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)

    assert ingest.main([]) == EXIT_OK
    assert ingest.main([]) == EXIT_OK

    assert len(stored_observations()) == len(hourly_observations)


def test_ingest_quarantines_rejected_rows_of_each_run(cli_env, invalid_observations):
    invalid_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)

    assert ingest.main([]) == EXIT_OK
    assert ingest.main([]) == EXIT_OK  # reprocessing = re-ingest: same observations, the run's own quarantine

    engine = create_db_engine(load_settings().database_url)
    try:
        runs = [run["run_id"] for run in SqlPipelineRunRepository(engine).recent("ingest")]
        quarantine = SqlRejectedObservationRepository(engine)
        assert quarantine.count_by_run(runs) == {run_id: 3 for run_id in runs}
        reasons = sorted(row["rejection_reason"] for row in quarantine.for_run(runs[0]))
    finally:
        engine.dispose()
    assert reasons == ["duplicated_time_utc", "duplicated_time_utc", "invalid_flag"]
    assert len(stored_observations()) == len(invalid_observations) - 3


def test_ingest_input_argument_overrides_dataset_path(cli_env, hourly_observations):
    other = cli_env / "other.csv"
    hourly_observations.head(50).to_csv(other, index=False)

    assert ingest.main(["--input", str(other)]) == EXIT_OK

    assert len(stored_observations()) == 50


def test_ingest_relative_input_is_resolved_like_dataset_path(cli_env, hourly_observations, monkeypatch):
    """A relative `--input` is read from the project root (as `DATASET_PATH` is), not from the current folder."""
    project_dir, elsewhere = cli_env / "project", cli_env / "elsewhere"
    (project_dir / "data").mkdir(parents=True)
    elsewhere.mkdir()
    hourly_observations.head(50).to_csv(project_dir / "data" / "other.csv", index=False)
    monkeypatch.setattr(config, "PROJECT_DIR", project_dir)
    monkeypatch.chdir(elsewhere)

    assert ingest.main(["--input", "data/other.csv"]) == EXIT_OK

    assert len(stored_observations()) == 50


def test_ingest_writes_log_file(cli_env, hourly_observations):
    hourly_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    log_file = cli_env / "logs" / "ingest.log"

    assert ingest.main(["--log-file", str(log_file)]) == EXIT_OK

    assert "Ingestion finished" in log_file.read_text(encoding="utf-8")


def test_ingest_missing_file_returns_exit_2(cli_env):
    assert ingest.main(["--input", str(cli_env / "missing.csv")]) == EXIT_INPUT_ERROR


def test_ingest_schema_error_returns_exit_2(cli_env, hourly_observations):
    hourly_observations.drop(columns=["load_mw"]).to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)

    assert ingest.main([]) == EXIT_INPUT_ERROR


def test_ingest_invalid_configuration_returns_exit_2(cli_env, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nvidia")  # without NVIDIA_API_KEY
    monkeypatch.setenv("NVIDIA_API_KEY", "")

    assert ingest.main([]) == EXIT_INPUT_ERROR


def test_ingest_unexpected_error_returns_exit_1(cli_env, monkeypatch):
    class BrokenService:
        def run(self):
            raise RuntimeError("database is locked")

    monkeypatch.setattr(ingest, "build_ingestion_service", lambda settings: BrokenService())

    assert ingest.main([]) == EXIT_FAILURE


# ---------------------------------------------------------------- train


def test_train_parse_args_defaults():
    args = train.parse_args([])

    assert args.tune is False
    assert args.log_file is None
    assert args.verbose is False


def test_ingest_then_train_saves_model_and_metrics(cli_env, training_span_observations, fast_hgb, capsys):
    training_span_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    assert ingest.main([]) == EXIT_OK

    assert train.main([]) == EXIT_OK

    metrics = json.loads((cli_env / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert (cli_env / "models" / "model.joblib").exists()
    assert set(metrics["metrics"]) == {"naive", "ridge", "hgb"}
    output = capsys.readouterr().out
    assert "<- saved" in output and metrics["model_version"] in output


def test_train_without_observations_returns_exit_2(cli_env):
    assert train.main([]) == EXIT_INPUT_ERROR

    assert not (cli_env / "models" / "model.joblib").exists()


def test_train_invalid_configuration_returns_exit_2(cli_env, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nvidia")  # without NVIDIA_API_KEY
    monkeypatch.setenv("NVIDIA_API_KEY", "")

    assert train.main([]) == EXIT_INPUT_ERROR


def test_train_unexpected_error_returns_exit_1(cli_env, monkeypatch):
    class BrokenService:
        def train(self, tune=False):
            raise RuntimeError("disk full")

    monkeypatch.setattr(train, "build_training_service", lambda settings: BrokenService())

    assert train.main([]) == EXIT_FAILURE


def test_train_passes_tune_flag_to_the_service(cli_env, monkeypatch):
    received = {}

    class RecordingService:
        def train(self, tune=False):
            received["tune"] = tune
            raise RuntimeError("stop here")

    monkeypatch.setattr(train, "build_training_service", lambda settings: RecordingService())

    train.main(["--tune"])

    assert received == {"tune": True}


# ---------------------------------------------------------------- forecast


@pytest.fixture
def trained(cli_env, training_span_observations, fast_hgb):
    """Database with observations up to mid-January 2026 and a trained model, through the real CLIs."""
    training_span_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    assert ingest.main([]) == EXIT_OK
    assert train.main([]) == EXIT_OK
    return cli_env


def test_forecast_parse_args_defaults():
    args = forecast.parse_args([])

    assert args.origin is None
    assert args.log_file is None
    assert args.verbose is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-01-14T23:00:00+00:00", datetime(2026, 1, 14, 23, tzinfo=timezone.utc)),
        ("2026-01-14T23:00", datetime(2026, 1, 14, 23, tzinfo=timezone.utc)),  # no timezone → UTC
    ],
)
def test_forecast_parse_origin(value, expected):
    assert forecast.parse_args(["--origin", value]).origin == expected


@pytest.mark.parametrize("value", ["yesterday", "2026-01-14T23:30:00+00:00"], ids=["not-iso", "not-on-the-hour"])
def test_forecast_invalid_origin_exits_with_2(value):
    with pytest.raises(SystemExit) as exit_info:
        forecast.parse_args(["--origin", value])

    assert exit_info.value.code == EXIT_INPUT_ERROR


def test_ingest_train_forecast_happy_path(trained, fake_weather, capsys):
    capsys.readouterr()  # discard the output of `train`

    assert forecast.main([]) == EXIT_OK

    report_file = trained / "reports" / "forecast_20260114T23.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["origin"] == "2026-01-14T23:00:00Z"
    assert len(report["predictions"]) == HORIZON_HOURS
    assert set(report["predictions"][0]) == {"time_utc", "predicted_mw"}
    assert report["model_version"].startswith(("naive-", "ridge-", "hgb-"))
    assert "Report written to" in capsys.readouterr().out
    assert fake_weather.origins == [datetime(2026, 1, 14, 23, tzinfo=timezone.utc)]


def test_forecast_with_explicit_origin(trained, fake_weather):
    assert forecast.main(["--origin", "2026-01-10T12:00:00+00:00"]) == EXIT_OK

    assert (trained / "reports" / "forecast_20260110T12.json").exists()


def test_forecast_saves_the_predictions_in_the_database(trained, fake_weather):
    assert forecast.main([]) == EXIT_OK

    engine = create_db_engine(load_settings().database_url)
    try:
        stored = SqlPredictionRepository(engine).between(
            datetime(2026, 1, 15, tzinfo=timezone.utc), datetime(2026, 1, 16, tzinfo=timezone.utc)
        )
    finally:
        engine.dispose()
    assert len(stored) == HORIZON_HOURS


def test_forecast_without_model_returns_exit_2(cli_env, hourly_observations, fake_weather):
    hourly_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    assert ingest.main([]) == EXIT_OK

    assert forecast.main([]) == EXIT_INPUT_ERROR

    assert not list(cli_env.glob("reports/forecast_*.json"))
    assert fake_weather.origins == []  # it fails before calling the weather service


def test_forecast_without_enough_history_returns_exit_2(trained, fake_weather):
    assert forecast.main(["--origin", "2024-11-02T00:00:00+00:00"]) == EXIT_INPUT_ERROR


def test_forecast_weather_service_down_falls_back_and_returns_exit_0(trained, monkeypatch):
    down = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 429"))
    monkeypatch.setattr(bootstrap, "OpenMeteoForecastClient", lambda: down)

    assert forecast.main([]) == EXIT_OK


@pytest.mark.usefixtures("no_weather_fallback")
def test_forecast_weather_service_down_returns_exit_1(trained, monkeypatch):
    down = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 503"))
    monkeypatch.setattr(bootstrap, "OpenMeteoForecastClient", lambda: down)

    assert forecast.main([]) == EXIT_FAILURE


def test_forecast_origin_outside_the_weather_window_returns_exit_2(trained, monkeypatch):
    """E.g. a database whose last observation is older than Open-Meteo's window: the user must update the data."""
    out_of_range = FakeWeatherForecastClient(error=OriginOutOfRangeError("Open-Meteo only serves ..."))
    monkeypatch.setattr(bootstrap, "OpenMeteoForecastClient", lambda: out_of_range)

    assert forecast.main([]) == EXIT_INPUT_ERROR


def test_forecast_unexpected_error_returns_exit_1(cli_env, monkeypatch):
    class BrokenService:
        def forecast(self, origin=None, explain=True):
            raise RuntimeError("database is locked")

    monkeypatch.setattr(forecast, "build_forecast_service", lambda settings: BrokenService())

    assert forecast.main([]) == EXIT_FAILURE


def test_forecast_report_includes_the_mock_explanation(trained, fake_weather, capsys):
    assert forecast.main([]) == EXIT_OK

    report = json.loads((trained / "reports" / "forecast_20260114T23.json").read_text(encoding="utf-8"))
    assert report["explanation"]
    assert (report["provider"], report["ai_model"]) == ("mock", None)
    assert "Explanation (mock)" in capsys.readouterr().out


def test_forecast_no_explain(trained, fake_weather):
    assert forecast.main(["--no-explain"]) == EXIT_OK

    report = json.loads((trained / "reports" / "forecast_20260114T23.json").read_text(encoding="utf-8"))
    assert (report["explanation"], report["provider"], report["ai_model"]) == (None, None, None)


def test_forecast_ai_provider_down_still_returns_exit_0(trained, fake_weather, monkeypatch):
    monkeypatch.setattr(bootstrap, "get_client", lambda settings: FailingAIClient())

    assert forecast.main([]) == EXIT_OK

    report = json.loads((trained / "reports" / "forecast_20260114T23.json").read_text(encoding="utf-8"))
    assert report["provider"] == "mock-fallback"
    assert report["explanation"]


def test_forecast_origin_on_the_hour_only_in_another_offset_exits_with_2():
    """23:00 at +05:30 is 17:30 UTC: rejected by argparse (exit 2), not by the service later (exit 1)."""
    with pytest.raises(SystemExit) as exit_info:
        forecast.parse_args(["--origin", "2026-11-07T23:00:00+05:30"])

    assert exit_info.value.code == EXIT_INPUT_ERROR


def test_forecast_origin_with_an_offset_is_returned_in_utc():
    assert forecast.parse_args(["--origin", "2026-11-07T23:30:00+05:30"]).origin == datetime(
        2026, 11, 7, 18, tzinfo=timezone.utc
    )
