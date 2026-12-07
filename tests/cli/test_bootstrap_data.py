"""Tests of `cli/bootstrap_data.py`: one command that builds a working state (database + model) from a clean clone.

The training policy is `PipelineService`'s (`tests/services/test_pipeline.py`); exit codes and runs recorded over
the real steps in `test_orchestration_behaviour.py`.
"""

import pytest

from energy_forecast import config
from energy_forecast.cli import EXIT_INPUT_ERROR, EXIT_OK, bootstrap_data

pytestmark = pytest.mark.usefixtures("restore_root_logger")


def test_parse_args_defaults():
    args = bootstrap_data.parse_args([])

    assert (args.input, args.retrain, args.log_file, args.verbose) == (None, False, None, False)


def test_keeping_an_existing_model_is_logged_with_how_to_retrain(cli_env, training_span_observations, fast_hgb):
    training_span_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    assert bootstrap_data.main([]) == EXIT_OK
    log_file = cli_env / "bootstrap.log"  # `setup_logging` replaces the root handlers, so `caplog` sees nothing

    assert bootstrap_data.main(["--log-file", str(log_file)]) == EXIT_OK

    # the data may have changed: say the model was kept and how to retrain
    assert "--retrain" in log_file.read_text(encoding="utf-8")


def test_relative_input_is_resolved_like_dataset_path(cli_env, training_span_observations, fast_hgb, monkeypatch):
    """A relative `--input` is read from the project root (as `DATASET_PATH` is), not from the current folder."""
    project_dir, elsewhere = cli_env / "project", cli_env / "elsewhere"
    (project_dir / "data").mkdir(parents=True)
    elsewhere.mkdir()
    training_span_observations.to_csv(project_dir / "data" / "other.csv", index=False)
    monkeypatch.setattr(config, "PROJECT_DIR", project_dir)
    monkeypatch.chdir(elsewhere)

    assert bootstrap_data.main(["--input", "data/other.csv"]) == EXIT_OK

    assert (cli_env / "models" / "model.joblib").exists()


def test_invalid_configuration_returns_exit_2_without_running_anything(cli_env, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nvidia")  # without NVIDIA_API_KEY
    monkeypatch.setenv("NVIDIA_API_KEY", "")

    assert bootstrap_data.main([]) == EXIT_INPUT_ERROR

    assert not (cli_env / "energy.db").exists()  # not even the database was created


def test_missing_dataset_returns_exit_2_and_trains_nothing(cli_env):
    assert bootstrap_data.main([]) == EXIT_INPUT_ERROR  # `cli_env` points DATASET_PATH to a file that doesn't exist

    assert not (cli_env / "models" / "model.joblib").exists()


def test_builds_a_working_state_from_a_dataset_url(cli_env, training_span_observations, fast_hgb, monkeypatch):
    """The real steps, with the dataset given as a `file://` URL in DATASET_PATH (what the deploy build does,
    without network): afterwards there is data in the database and a trained model, and no forecast was made."""
    csv_path = cli_env / "remote" / "energy_weather_es_hourly.csv"
    csv_path.parent.mkdir()
    training_span_observations.to_csv(csv_path, index=False)
    monkeypatch.setenv("DATASET_PATH", csv_path.as_uri())

    assert bootstrap_data.main([]) == EXIT_OK

    assert (cli_env / "models" / "model.joblib").exists()
    assert (cli_env / "reports" / "metrics.json").exists()
    assert not list((cli_env / "reports").glob("forecast_*.json"))
    assert (cli_env / "energy.db").stat().st_size > 0
