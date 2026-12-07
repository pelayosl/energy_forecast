"""Tests of `cli/bootstrap_data.py`: one command that builds a working state (database + model) from a clean clone."""

import pytest

from energy_forecast.cli import EXIT_FAILURE, EXIT_INPUT_ERROR, EXIT_OK, bootstrap_data, ingest, train

pytestmark = pytest.mark.usefixtures("restore_root_logger")


@pytest.fixture
def recorded_steps(monkeypatch):
    """Replaces `ingest` and `train` with recorders that return 0; `codes` changes the code a step returns."""
    calls: list[tuple[str, list[str]]] = []
    codes = {"ingest": EXIT_OK, "train": EXIT_OK}

    def recorder(name):
        def fake_main(argv):
            calls.append((name, argv))
            return codes[name]
        return fake_main

    for name, module in (("ingest", ingest), ("train", train)):
        monkeypatch.setattr(module, "main", recorder(name))
    return calls, codes


def step_names(calls):
    return [name for name, _ in calls]


def create_model_file(cli_env):
    model = cli_env / "models" / "model.joblib"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"not a real model: only its existence matters here")


def test_parse_args_defaults():
    args = bootstrap_data.parse_args([])

    assert (args.input, args.retrain, args.log_file, args.verbose) == (None, False, None, False)


def test_without_a_model_it_ingests_and_trains(cli_env, recorded_steps):
    calls, _ = recorded_steps

    assert bootstrap_data.main([]) == EXIT_OK

    assert step_names(calls) == ["ingest", "train"]


def test_with_a_model_it_only_ingests(cli_env, recorded_steps):
    calls, _ = recorded_steps
    create_model_file(cli_env)

    assert bootstrap_data.main([]) == EXIT_OK

    assert step_names(calls) == ["ingest"]


def test_keeping_an_existing_model_is_logged_with_how_to_retrain(cli_env, recorded_steps):
    create_model_file(cli_env)
    log_file = cli_env / "bootstrap.log"  # `setup_logging` replaces the root handlers, so `caplog` sees nothing

    bootstrap_data.main(["--log-file", str(log_file)])

    # the data may have changed: say the model was kept and how to retrain
    assert "--retrain" in log_file.read_text(encoding="utf-8")


def test_retrain_trains_even_with_a_model(cli_env, recorded_steps):
    calls, _ = recorded_steps
    create_model_file(cli_env)

    assert bootstrap_data.main(["--retrain"]) == EXIT_OK

    assert step_names(calls) == ["ingest", "train"]


def test_input_and_logging_options_are_passed_on(cli_env, recorded_steps):
    calls, _ = recorded_steps
    log_file = cli_env / "bootstrap.log"

    bootstrap_data.main(["--input", "https://example.org/data.csv", "--log-file", str(log_file), "-v"])

    common = ["--log-file", str(log_file), "-v"]
    assert dict(calls) == {"ingest": ["--input", "https://example.org/data.csv", *common], "train": common}


@pytest.mark.parametrize(
    ("failing", "code", "ran"),
    [
        ("ingest", EXIT_INPUT_ERROR, ["ingest"]),
        ("ingest", EXIT_FAILURE, ["ingest"]),
        ("train", EXIT_INPUT_ERROR, ["ingest", "train"]),
        ("train", EXIT_FAILURE, ["ingest", "train"]),
    ],
)
def test_stops_at_the_first_failing_step_and_returns_its_code(cli_env, recorded_steps, failing, code, ran):
    calls, codes = recorded_steps
    codes[failing] = code

    assert bootstrap_data.main([]) == code

    assert step_names(calls) == ran


def test_invalid_configuration_returns_exit_2_without_running_anything(cli_env, recorded_steps, monkeypatch):
    calls, _ = recorded_steps
    monkeypatch.setenv("AI_PROVIDER", "nvidia")  # without NVIDIA_API_KEY
    monkeypatch.setenv("NVIDIA_API_KEY", "")

    assert bootstrap_data.main([]) == EXIT_INPUT_ERROR

    assert calls == []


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

    # Second run (e.g. a redeploy with a warm disk): the model exists, so it only re-ingests
    monkeypatch.setattr(train, "main", lambda argv: pytest.fail("train should not run when a model exists"))
    assert bootstrap_data.main([]) == EXIT_OK
