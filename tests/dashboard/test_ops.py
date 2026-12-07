"""Data shaping of the operations view: pure functions, no Streamlit (DEVELOPMENT_PLAN 3.3)."""

from datetime import datetime, timedelta, timezone

import pytest

from dashboard.ops import (
    CHECK_NAMES,
    LIVE_MAE,
    TEST_MAE,
    age_label,
    drift_badge,
    errors_frame,
    mae_by_hour_frame,
    run_badge,
    runs_frame,
    status_badge,
)
from energy_forecast.domain.models import HealthChecks, LiveMetrics, ModelMetrics, PipelineRun
from energy_forecast.domain.monitoring import DRIFT_FACTOR, MIN_DRIFT_HOURS
from tests.api.test_queries_api import TRAINING_RESULT

UTC = timezone.utc
NOW = datetime(2026, 7, 8, 12, tzinfo=UTC)


def _live(mae_by_hour=None, drift=None) -> LiveMetrics:
    return LiveMetrics(
        start=NOW - timedelta(days=7), end=NOW, days=7, verified_hours=48,
        metrics=ModelMetrics(mae=700.0, rmse=900.0, mape=2.5), mae_by_hour=mae_by_hour, test_mae_mw=640.0,
        mae_ratio=1.09, model_versions=("hgb-test-v1",), current_model_verified_hours=48,
        current_model_mae_mw=700.0, drift=drift,
    )


def test_every_health_check_has_a_name():
    assert set(CHECK_NAMES) == set(HealthChecks.model_fields)


@pytest.mark.parametrize("status, color", [("ok", "green"), ("degraded", "orange")])
def test_status_badge_has_text_and_icon_not_only_colour(status, color):
    label, badge_color, icon = status_badge(status)

    assert badge_color == color
    assert label and icon.startswith(":material/")


@pytest.mark.parametrize("drift, color", [(False, "green"), (True, "red"), (None, "gray")])
def test_drift_badge(drift, color):
    label, badge_color, _ = drift_badge(drift, test_mae_mw=640.0)

    assert badge_color == color
    if drift:
        assert f"{DRIFT_FACTOR} ×" in label  # built from the domain rule, not a copy of it


def test_drift_badge_without_a_test_mae_says_so():
    assert "test MAE" in drift_badge(None, test_mae_mw=None)[0]
    assert str(MIN_DRIFT_HOURS) in drift_badge(None, test_mae_mw=640.0)[0]


@pytest.mark.parametrize("status, color", [("ok", "green"), ("error", "red"), ("running", "blue")])
def test_run_badge(status, color):
    assert run_badge(status)[1] == color


def test_mae_by_hour_puts_live_next_to_test_for_every_local_hour():
    frame = mae_by_hour_frame(_live(mae_by_hour={8: 900.0, 20: 1_100.0}), TRAINING_RESULT)

    assert list(frame.columns) == ["Hour", LIVE_MAE, TEST_MAE]
    assert frame["Hour"].tolist()[:2] == ["00:00", "01:00"] and len(frame) == 24
    assert frame.loc[8, LIVE_MAE] == 900.0
    assert frame[LIVE_MAE].isna().sum() == 22  # hours without verified predictions are gaps, not zeros
    assert (frame[TEST_MAE] == 600.0).all()


def test_mae_by_hour_without_live_data_or_model():
    frame = mae_by_hour_frame(_live(mae_by_hour=None), None)

    assert frame[LIVE_MAE].isna().all() and frame[TEST_MAE].isna().all()


def test_runs_frame_in_madrid_time_with_duration():
    runs = (
        PipelineRun(run_id="a", kind="forecast", status="error", started_at=NOW, finished_at=NOW + timedelta(seconds=3),
                    rows=0, error="ExternalServiceError"),
        PipelineRun(run_id="b", kind="ingest", status="running", started_at=NOW, finished_at=None, rows=0, error=None),
    )

    frame = runs_frame(runs)

    assert list(frame.columns) == ["Started", "Kind", "Status", "Duration (s)", "Rows", "Error"]
    assert frame["Started"].iloc[0] == "Wed 08 Jul 14:00:00"  # 12:00 UTC in summer
    assert frame["Duration (s)"].iloc[0] == 3.0
    assert frame["Duration (s)"].isna().iloc[1]
    assert frame["Error"].iloc[0] == "ExternalServiceError"


@pytest.mark.parametrize("delta, text", [(timedelta(seconds=30), "just now"), (timedelta(minutes=5), "5 min ago"),
                                         (timedelta(hours=3), "3 h ago"), (timedelta(days=2, hours=5), "2 d ago")])
def test_age_label(delta, text):
    assert age_label(NOW - delta, NOW) == text


def test_errors_frame_lists_request_ids_newest_first():
    records = [
        {"time": NOW, "action": "Regenerate explanation", "status": 502, "code": "upstream_error",
         "message": "AI provider failed", "request_id": "abc"},
        {"time": NOW - timedelta(minutes=1), "action": "Load", "status": None, "code": "api_unavailable",
         "message": "Cannot reach", "request_id": "def"},
    ]

    frame = errors_frame(records)

    assert list(frame.columns) == ["Time", "Action", "HTTP", "Code", "Request id", "Message"]
    assert frame["Request id"].tolist() == ["abc", "def"]
    assert frame["Time"].iloc[0] == "Wed 08 Jul 14:00:00"
    assert frame["HTTP"].tolist()[0] == 502 and str(frame["HTTP"].dtype) == "Int64"  # not 502.0 next to a gap


def test_errors_frame_empty():
    assert errors_frame([]).empty
