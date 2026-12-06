"""Monitoring: stored predictions compared with the real demand ingested afterwards (pure, no I/O).

The same "most recent prediction per hour" rule serves `/history` (what the dashboard draws) and `/metrics` (what
its error is computed from), so both always talk about the same predictions.
"""

from datetime import datetime

import pandas as pd

from energy_forecast.domain.evaluation import evaluate, mae_by_hour
from energy_forecast.domain.models import LiveMetrics

TARGET_TIME = "target_time_utc"


def latest_prediction_per_hour(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per target hour, indexed by `target_time_utc`, from the rows `PredictionRepository.between` returns.

    When several runs predicted the same hour, the one with the latest origin wins (the shortest lead time, the best
    informed); for reruns of the same origin, the one saved last.
    """
    return (
        predictions.sort_values(["origin", "created_at"], kind="stable")
        .drop_duplicates(TARGET_TIME, keep="last")
        .set_index(TARGET_TIME)
        .sort_index()
    )


DRIFT_FACTOR = 1.5  # live MAE above 1.5 × the test MAE = drift (DEVELOPMENT_PLAN 2.4)
MIN_DRIFT_HOURS = 24  # fewer verified hours give a noisy MAE: no verdict (decided by the user, step 2.4)


def is_drift(live_mae_mw: float, test_mae_mw: float | None, verified_hours: int) -> bool | None:
    """`True` if the live MAE is more than `DRIFT_FACTOR` times the test MAE; `None` (unknown) without a test MAE
    to compare with or with fewer than `MIN_DRIFT_HOURS` verified hours."""
    if not test_mae_mw or verified_hours < MIN_DRIFT_HOURS:
        return None
    return live_mae_mw > DRIFT_FACTOR * test_mae_mw


def live_metrics(
    real: pd.Series,
    predictions: pd.DataFrame,
    *,
    start: datetime,
    end: datetime,
    days: int,
    test_mae_mw: float | None,
    current_model_version: str | None,
) -> LiveMetrics:
    """Error of `predictions` (rows of `PredictionRepository.between`) against `real` (`load_mw` indexed by a
    tz-aware `time_utc`), counting only the hours where both are known.

    `test_mae_mw` is the test MAE of `current_model_version` (the saved model). Drift only judges the hours that
    model predicted: right after a retrain, older hours would be compared with another model's test MAE (decided by
    the user, step 2.4). The other figures cover every verified hour of the window.
    """
    latest = latest_prediction_per_hour(predictions)
    verified = latest.join(real.rename("real_mw"), how="inner").dropna(subset=["real_mw", "predicted_mw"])
    if verified.empty:
        return LiveMetrics(start=start, end=end, days=days, verified_hours=0, metrics=None, mae_by_hour=None,
                           test_mae_mw=test_mae_mw, mae_ratio=None, model_versions=(), drift=None,
                           current_model_verified_hours=0, current_model_mae_mw=None)

    metrics = evaluate(verified["real_mw"], verified["predicted_mw"])
    current = verified[verified["model_version"] == current_model_version]
    current_mae = float((current["real_mw"] - current["predicted_mw"]).abs().mean()) if len(current) else None
    return LiveMetrics(
        start=start,
        end=end,
        days=days,
        verified_hours=len(verified),
        metrics=metrics,
        mae_by_hour=mae_by_hour(verified["real_mw"], verified["predicted_mw"]),
        test_mae_mw=test_mae_mw,
        mae_ratio=metrics.mae / test_mae_mw if test_mae_mw else None,  # no ratio against a missing or zero MAE
        model_versions=tuple(verified["model_version"].unique()),  # oldest first: `verified` is sorted by hour
        current_model_verified_hours=len(current),
        current_model_mae_mw=current_mae,
        drift=None if current_mae is None else is_drift(current_mae, test_mae_mw, len(current)),
    )
