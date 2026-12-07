"""Pipeline CLI: `ingest` → `train` (when needed) → `forecast`, stopping at the first failure.

Usage: python -m energy_forecast.cli.pipeline [--train {auto,always,never}] [--no-explain] [--log-file PATH] [-v]

The orchestration (order, training policy, stop at the first failure) is `PipelineService`; this CLI only maps its
result to the same outputs as the step CLIs (metrics table, forecast report) and its error to an exit code: 0 ok,
2 bad input (missing dataset, not enough history, no model), 1 Open-Meteo down or unexpected error.
Every step is recorded in `pipeline_runs`.

Training is the slow step and the saved model does not need to change every day, so by
default (`--train auto`) it only runs when there is no trained model yet.

`scripts/run_pipeline.sh` wraps this command for cron (and optionally refreshes dsia-dataset first).
"""

import argparse
import sys
from pathlib import Path

from energy_forecast.bootstrap import build_pipeline_service
from energy_forecast.cli import EXIT_INPUT_ERROR, EXIT_OK, exit_code_for, load_cli_settings
from energy_forecast.cli.forecast import format_forecast, report_path, write_report
from energy_forecast.cli.train import format_metrics_table
from energy_forecast.logging_config import get_logger, setup_logging
from energy_forecast.services.pipeline import TRAIN_POLICIES

logger = get_logger("cli.pipeline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Reads the arguments; with `argv=None` uses the command line."""
    parser = argparse.ArgumentParser(description="Run the whole pipeline: ingest → train (when needed) → forecast.")
    parser.add_argument(
        "--train", choices=TRAIN_POLICIES, default="auto",
        help="auto (default): train only if there is no trained model; always: retrain; never: skip training.",
    )
    parser.add_argument(
        "--no-explain", dest="explain", action="store_false",
        help="Forecast without the AI explanation (no call to the AI provider).",
    )
    parser.add_argument("--log-file", type=Path, help="Also write the log of every step to this file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the pipeline and returns 0, or the exit code of the error that stopped it (1 or 2)."""
    args = parse_args(argv)

    settings = load_cli_settings()
    if settings is None:
        return EXIT_INPUT_ERROR
    setup_logging("DEBUG" if args.verbose else settings.log_level, log_file=args.log_file)

    try:
        result = build_pipeline_service(settings).run(train=args.train, explain=args.explain)
        path = report_path(settings.reports_dir, result.forecast)
        write_report(result.forecast, path)  # e.g. a read-only `reports/` → logged exit 1, not a raw traceback
    except Exception as exc:
        return exit_code_for(exc, logger)

    if result.training is not None:
        print(format_metrics_table(result.training) + "\n")
    print(format_forecast(result.forecast))
    print(f"\nReport written to {path}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
