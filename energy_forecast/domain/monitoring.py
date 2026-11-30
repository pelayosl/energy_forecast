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


def live_metrics(
    real: pd.Series,
    predictions: pd.DataFrame,
    *,
    start: datetime,
    end: datetime,
    days: int,
    test_mae_mw: float | None,
) -> LiveMetrics:
    """Error of `predictions` (rows of `PredictionRepository.between`) against `real` (`load_mw` indexed by a
    tz-aware `time_utc`), counting only the hours where both are known.
    """
    latest = latest_prediction_per_hour(predictions)
    verified = latest.join(real.rename("real_mw"), how="inner").dropna(subset=["real_mw", "predicted_mw"])
    if verified.empty:
        return LiveMetrics(start=start, end=end, days=days, verified_hours=0, metrics=None, mae_by_hour=None,
                           test_mae_mw=test_mae_mw, mae_ratio=None, model_versions=())

    metrics = evaluate(verified["real_mw"], verified["predicted_mw"])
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
    )
