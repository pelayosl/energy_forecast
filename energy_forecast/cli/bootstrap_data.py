"""Bootstrap: one command that builds a working state from a clean clone: `ingest` → `train` (if there is no model).

Usage: python -m energy_forecast.cli.bootstrap_data [--input PATH_OR_URL] [--retrain] [--log-file PATH] [-v]

Used by the README quickstart, the CI integration job and the deploy build. The dataset comes from `--input` or
`DATASET_PATH`, which can be a local path or a URL (`http(s)://`, `file://`), so a server with an empty disk can
download it.

It is `PipelineService` without the forecast: a build must not depend on Open-Meteo (nor on the dataset's last hour
being inside its window). The forecast belongs to the daily run.

Same exit-code contract as the other CLIs: 0 ok · 2 bad input (invalid configuration, missing file or URL,
invalid schema, not enough history) · 1 unexpected failure.
"""

import argparse
import sys
from pathlib import Path

from energy_forecast.bootstrap import build_pipeline_service
from energy_forecast.cli import EXIT_INPUT_ERROR, EXIT_OK, exit_code_for, load_cli_settings
from energy_forecast.cli.train import format_metrics_table
from energy_forecast.config import Settings
from energy_forecast.logging_config import get_logger, setup_logging

logger = get_logger("cli.bootstrap_data")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Reads the arguments; with `argv=None` uses the command line."""
    parser = argparse.ArgumentParser(
        description="Build a working state from a clean clone: ingest the dataset and train if there is no model."
    )
    parser.add_argument("--input", help="Path or URL of the CSV (default: DATASET_PATH from the configuration).")
    parser.add_argument("--retrain", action="store_true", help="Train even if a model already exists.")
    parser.add_argument("--log-file", type=Path, help="Also write the log of every step to this file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs ingest (+ train when needed) and returns 0, or the exit code of the error that stopped it (1 or 2)."""
    args = parse_args(argv)

    settings = load_cli_settings()
    if settings is None:
        return EXIT_INPUT_ERROR
    if args.input:
        # `model_copy` skips the validators: resolve it here so a relative `--input` means what `DATASET_PATH` means
        settings = settings.model_copy(update={"dataset_path": Settings.resolve_dataset_path(args.input)})
    setup_logging("DEBUG" if args.verbose else settings.log_level, log_file=args.log_file)

    try:
        result = build_pipeline_service(settings).run(train="always" if args.retrain else "auto", forecast=False)
    except Exception as exc:
        return exit_code_for(exc, logger)

    if result.training is None:
        logger.info("Kept the existing model %s (use --retrain if the dataset changed)", settings.model_path)
    else:
        print(format_metrics_table(result.training))
    logger.info("Bootstrap finished: data in the database and a trained model at %s", settings.model_path)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
