"""Tests of `domain.monitoring`: stored predictions compared with the real demand ingested afterwards."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from energy_forecast.domain.monitoring import latest_prediction_per_hour, live_metrics

T0 = datetime(2025, 1, 8, 0, 0, tzinfo=timezone.utc)  # 01:00 in Madrid
START, END = T0, T0 + timedelta(hours=23)
COLUMNS = ["run_id", "created_at", "origin", "target_time_utc", "predicted_mw", "model_version"]


def hour(offset: int) -> pd.Timestamp:
    return pd.Timestamp(T0) + pd.Timedelta(hours=offset)


def prediction_rows(*rows: tuple) -> pd.DataFrame:
    """Rows of `(target offset, predicted_mw, origin offset, created offset, model_version)`, as `between` returns."""
    return pd.DataFrame(
        [
            {
                "run_id": f"run-{origin}-{created}",
                "created_at": hour(created),
                "origin": hour(origin),
                "target_time_utc": hour(target),
                "predicted_mw": predicted,
                "model_version": version,
            }
            for target, predicted, origin, created, version in rows
        ],
        columns=COLUMNS,
    )


def real(values: dict[int, float]) -> pd.Series:
    index = pd.DatetimeIndex([hour(offset) for offset in values], name="time_utc")
    return pd.Series(list(values.values()), index=index, name="load_mw", dtype=float)


def report(real_series, predictions, test_mae_mw=None):
    return live_metrics(real_series, predictions, start=START, end=END, days=1, test_mae_mw=test_mae_mw)


# ---------------------------------------------------------------- latest prediction per hour


def test_the_shortest_lead_time_wins():
    rows = prediction_rows((5, 100.0, -1, -1, "v1"), (5, 200.0, 2, 2, "v1"), (6, 300.0, -1, -1, "v1"))

    latest = latest_prediction_per_hour(rows)

    assert latest["predicted_mw"].to_dict() == {hour(5): 200.0, hour(6): 300.0}


def test_for_a_rerun_of_the_same_origin_the_one_saved_last_wins():
    rows = prediction_rows((5, 999.0, 0, 3, "v2"), (5, 100.0, 0, 1, "v1"))

    latest = latest_prediction_per_hour(rows)

    assert latest.loc[hour(5), ["predicted_mw", "model_version"]].tolist() == [999.0, "v2"]


def test_latest_of_no_predictions_is_empty():
    assert latest_prediction_per_hour(prediction_rows()).empty


# ---------------------------------------------------------------- live metrics


def test_known_errors_give_known_metrics():
    predictions = prediction_rows((0, 110.0, -1, -1, "v1"), (1, 190.0, -1, -1, "v1"), (2, 330.0, -1, -1, "v1"))

    result = report(real({0: 100.0, 1: 200.0, 2: 300.0}), predictions)

    assert result.verified_hours == 3
    assert result.metrics.mae == pytest.approx(50 / 3)  # (10 + 10 + 30) / 3
    assert result.metrics.rmse == pytest.approx(np.sqrt(1100 / 3))  # (100 + 100 + 900) / 3
    assert result.metrics.mape == pytest.approx((0.10 + 0.05 + 0.10) / 3 * 100)
    assert result.model_versions == ("v1",)


def test_mae_by_hour_uses_the_local_hour():
    predictions = prediction_rows((0, 110.0, -1, -1, "v1"), (1, 230.0, -1, -1, "v1"))

    result = report(real({0: 100.0, 1: 200.0}), predictions)

    assert result.mae_by_hour == {1: 10.0, 2: 30.0}  # 00:00 and 01:00 UTC are 01:00 and 02:00 in Madrid (CET)


def test_only_hours_with_both_values_are_verified():
    predictions = prediction_rows(
        (0, 110.0, -1, -1, "v1"),  # verified
        (1, 500.0, -1, -1, "v1"),  # real demand unknown (NaN, e.g. a blackout)
        (3, 500.0, -1, -1, "v2"),  # no observation yet (a future hour)
    )

    result = report(real({0: 100.0, 1: np.nan, 2: 300.0}), predictions)

    assert result.verified_hours == 1
    assert result.metrics.mae == pytest.approx(10.0)
    assert result.model_versions == ("v1",)  # only the versions behind the verified hours


def test_ratio_to_the_test_mae():
    result = report(real({0: 100.0}), prediction_rows((0, 120.0, -1, -1, "v1")), test_mae_mw=10.0)

    assert result.test_mae_mw == 10.0
    assert result.mae_ratio == pytest.approx(2.0)


def test_without_test_mae_there_is_no_ratio():
    result = report(real({0: 100.0}), prediction_rows((0, 120.0, -1, -1, "v1")))

    assert result.metrics is not None
    assert result.test_mae_mw is None and result.mae_ratio is None


def test_nothing_verified_yet_is_an_empty_report_not_an_error():
    result = report(real({0: 100.0}), prediction_rows((5, 120.0, 4, 4, "v1")), test_mae_mw=640.0)

    assert result.verified_hours == 0
    assert (result.metrics, result.mae_by_hour, result.mae_ratio) == (None, None, None)
    assert result.test_mae_mw == 640.0  # still useful as the reference
    assert result.model_versions == ()
    assert (result.start, result.end, result.days) == (START, END, 1)


def test_model_versions_are_listed_oldest_first_not_by_name():
    """After moving from Ridge to HGB, `hgb-...` sorts first by name but is the newest model."""
    predictions = prediction_rows(
        (0, 110.0, -1, -1, "ridge-20261101T000000Z"), (1, 210.0, -1, -1, "hgb-20261120T000000Z"),
        (2, 310.0, -1, -1, "ridge-20261101T000000Z"),  # an older run that still has the latest prediction for hour 2
    )

    result = report(real({0: 100.0, 1: 200.0, 2: 300.0}), predictions)

    assert result.model_versions == ("ridge-20261101T000000Z", "hgb-20261120T000000Z")
