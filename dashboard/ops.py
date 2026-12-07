"""Turns the operations endpoints into what the operations view shows: pure functions, no Streamlit, unit-tested.

Status colours always come with a label and an icon, so a state is never told by colour alone.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from dashboard.shaping import LOCAL_TIMEZONE
from energy_forecast.domain.models import LiveMetrics, PipelineRun, TrainingResult
from energy_forecast.domain.monitoring import DRIFT_FACTOR, MIN_DRIFT_HOURS

Badge = tuple[str, str, str]  # (label, colour, icon) for `st.badge`

CHECK_NAMES = {
    "model": "Model",
    "database": "Database",
    "last_pipeline_run": "Last pipeline run",
    "ai_provider": "AI provider",
    "drift": "Drift",
}
LIVE_MAE = "Live MAE"
TEST_MAE = "Test MAE"
TIME_FORMAT = "%a %d %b %H:%M:%S"
OK_ICON = ":material/check_circle:"


def status_badge(status: str) -> Badge:
    if status == "ok":
        return "OK", "green", OK_ICON
    return "Degraded", "orange", ":material/warning:"


def drift_badge(drift: bool | None, test_mae_mw: float | None) -> Badge:
    """The verdict of `domain.monitoring.is_drift`; `None` means no test MAE or too few hours of the current model."""
    if drift is None and not test_mae_mw:
        return "Drift: no test MAE of the model to compare with", "gray", ":material/hourglass_empty:"
    if drift is None:
        label = f"Drift: fewer than {MIN_DRIFT_HOURS} verified hours of the current model"
        return label, "gray", ":material/hourglass_empty:"
    if drift:
        return f"Drift: live error over {DRIFT_FACTOR} × test error, retrain", "red", ":material/trending_up:"
    return "No drift", "green", OK_ICON


def run_badge(status: str) -> Badge:
    return {
        "ok": ("OK", "green", OK_ICON),
        "error": ("Failed", "red", ":material/error:"),
    }.get(status, ("Running", "blue", ":material/autorenew:"))


def age_label(moment: datetime, now: datetime) -> str:
    seconds = (now - moment).total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60:.0f} min ago"
    if seconds < 86_400:
        return f"{seconds // 3600:.0f} h ago"
    return f"{seconds // 86_400:.0f} d ago"


def local_time(moment: datetime) -> str:
    return moment.astimezone(LOCAL_TIMEZONE).strftime(TIME_FORMAT)


def mae_by_hour_frame(live: LiveMetrics, model: TrainingResult | None) -> pd.DataFrame:
    """Live MAE next to the model's test MAE for each local hour; hours without data are gaps (NaN)."""
    live_by_hour = live.mae_by_hour or {}
    test_by_hour = model.mae_by_hour if model is not None else {}
    return pd.DataFrame({
        "Hour": [f"{hour:02d}:00" for hour in range(24)],
        LIVE_MAE: [live_by_hour.get(hour) for hour in range(24)],
        TEST_MAE: [test_by_hour.get(hour) for hour in range(24)],
    }).astype({LIVE_MAE: float, TEST_MAE: float})


def runs_frame(runs: tuple[PipelineRun, ...]) -> pd.DataFrame:
    return pd.DataFrame({
        "Started": [local_time(run.started_at) for run in runs],
        "Kind": [run.kind for run in runs],
        "Status": [run_badge(run.status)[0] for run in runs],
        "Duration (s)": [None if run.finished_at is None else (run.finished_at - run.started_at).total_seconds()
                         for run in runs],
        "Rows": [run.rows for run in runs],
        "Error": [run.error for run in runs],
    }).astype({"Duration (s)": float})


def errors_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """The failed calls recorded by `state.show_error`, newest first."""
    return pd.DataFrame({
        "Time": [local_time(record["time"]) for record in records],
        "Action": [record["action"] for record in records],
        "HTTP": pd.Series([record["status"] for record in records], dtype="Int64"),  # None for no answer
        "Code": [record["code"] for record in records],
        "Request id": [record["request_id"] for record in records],
        "Message": [record["message"] for record in records],
    })
