"""Bootstrap: one command that builds a working state from a clean clone: `ingest` → `train` (if there is no model).

Usage: python -m energy_forecast.cli.bootstrap_data [--input PATH_OR_URL] [--retrain] [--log-file PATH] [-v]

Used by the README quickstart, the CI integration job and the deploy build. The dataset comes from `--input` or
`DATASET_PATH`, which can be a local path or a URL (`http(s)://`, `file://`), so a server with an empty disk can
download it.

Unlike `pipeline`, it makes no forecast: a build must not depend on Open-Meteo (nor on the dataset's last hour
being inside its window). The forecast belongs to the daily run.

Same exit-code contract as the other CLIs: 0 ok, or the code of the first step that failed
(2 bad input: missing file or URL, invalid schema, not enough history · 1 unexpected failure).
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from energy_forecast.cli import EXIT_INPUT_ERROR, EXIT_OK, ingest, load_cli_settings, train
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


def plan_steps(args: argparse.Namespace, model_exists: bool) -> list[tuple[str, Callable[[list[str]], int], list[str]]]:
    """Steps to run, in order: `(name, main function, argv)`."""
    common = (["--log-file", str(args.log_file)] if args.log_file else []) + (["-v"] if args.verbose else [])
    steps = [("ingest", ingest.main, (["--input", args.input] if args.input else []) + common)]
    if args.retrain or not model_exists:
        steps.append(("train", train.main, common))
    return steps


def main(argv: list[str] | None = None) -> int:
    """Runs the steps in order and returns 0, or the exit code of the first step that failed (1 or 2)."""
    args = parse_args(argv)

    settings = load_cli_settings()
    if settings is None:
        return EXIT_INPUT_ERROR
    level = "DEBUG" if args.verbose else settings.log_level
    setup_logging(level, log_file=args.log_file)

    model_exists = settings.model_path.exists()
    steps = plan_steps(args, model_exists=model_exists)
    logger.info("Bootstrap started: %s", " -> ".join(name for name, _, _ in steps))
    if model_exists and not args.retrain:
        logger.info("Keeping the existing model %s (use --retrain if the dataset changed)", settings.model_path)
    for name, step_main, step_argv in steps:
        code = step_main(step_argv)
        # Each step reconfigures logging with the same options; restore it for this command's own messages
        setup_logging(level, log_file=args.log_file)
        if code != EXIT_OK:
            logger.error("Bootstrap stopped: step '%s' failed with exit code %s", name, code)
            return code

    logger.info("Bootstrap finished: data in the database and a trained model at %s", settings.model_path)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
