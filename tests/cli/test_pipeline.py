"""Tests of the pipeline CLI (`cli/pipeline.py`): arguments, configuration errors and a full real run.

The order of the steps and the training policy are `PipelineService`'s (`tests/services/test_pipeline.py`); exit
codes and runs recorded for each failure, over the real steps, in `test_orchestration_behaviour.py`.
"""

import json

import pytest

from energy_forecast.cli import EXIT_INPUT_ERROR, EXIT_OK, pipeline

pytestmark = pytest.mark.usefixtures("restore_root_logger")


def test_parse_args_defaults():
    args = pipeline.parse_args([])

    assert (args.train, args.explain, args.log_file, args.verbose) == ("auto", True, None, False)


def test_parse_args_rejects_an_unknown_training_policy():
    with pytest.raises(SystemExit) as exit_info:
        pipeline.parse_args(["--train", "sometimes"])

    assert exit_info.value.code == EXIT_INPUT_ERROR  # argparse exits with 2, the same as an input error


def test_main_invalid_configuration_returns_exit_2_without_running_anything(cli_env, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nvidia")  # without NVIDIA_API_KEY
    monkeypatch.setenv("NVIDIA_API_KEY", "")

    assert pipeline.main([]) == EXIT_INPUT_ERROR

    assert not (cli_env / "energy.db").exists()  # not even the database was created


def test_full_pipeline_with_the_real_steps(cli_env, training_span_observations, fast_hgb, fake_weather, capsys):
    training_span_observations.to_csv(cli_env / "energy_weather_es_hourly.csv", index=False)
    log_file = cli_env / "logs" / "pipeline.log"

    # First run: there is no model, so it trains
    assert pipeline.main(["--log-file", str(log_file)]) == EXIT_OK

    assert (cli_env / "models" / "model.joblib").exists()
    report = json.loads((cli_env / "reports" / "forecast_20260114T23.json").read_text(encoding="utf-8"))
    assert len(report["predictions"]) == 24
    log = log_file.read_text(encoding="utf-8")
    for message in ("Ingestion finished", "Training finished", "Forecast finished", "Pipeline finished"):
        assert message in log
    output = capsys.readouterr().out
    assert "<- saved" in output  # the metrics table
    assert "Report written to" in output

    # Second run: the model exists, so it does not train
    second_log = cli_env / "logs" / "second.log"
    assert pipeline.main(["--log-file", str(second_log)]) == EXIT_OK

    assert "Training started" not in second_log.read_text(encoding="utf-8")
    assert "<- saved" not in capsys.readouterr().out
