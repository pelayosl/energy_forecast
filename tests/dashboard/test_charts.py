"""ECharts options of the product view (pure dicts, no Streamlit)."""

import pandas as pd

from dashboard.charts import context_chart, history_chart, mae_by_hour_chart, week_ago_chart
from dashboard.ops import LIVE_MAE, TEST_MAE
from dashboard.shaping import HOUR, PREDICTED, REAL, WEEK_AGO


def _frame(*columns: str) -> pd.DataFrame:
    return pd.DataFrame({HOUR: ["a", "b", "c"], **{column: [1.0, None, 3.0] for column in columns}})


def _series_names(option: dict) -> list[str]:
    return [series["name"] for series in option["series"]]


def test_context_chart_marks_the_forecast_hours():
    frame = _frame(REAL, PREDICTED)

    option = context_chart(frame, forecast_hours=2)

    assert option["dataset"]["source"] is frame  # sent as Arrow, not as lists
    assert option["xAxis"]["type"] == "category"  # labels in Madrid time, see shaping.py
    assert _series_names(option) == [REAL, PREDICTED]  # same order (= colour) in every chart
    predicted = option["series"][1]
    # Row positions, not labels: on a category axis a number is a position, and labels can repeat
    assert predicted["markArea"]["data"] == [[{"xAxis": 1, "name": "Forecast"}, {"xAxis": 2}]]


def test_week_ago_chart_keeps_the_entity_colours():
    option = week_ago_chart(_frame(WEEK_AGO, PREDICTED))

    assert _series_names(option) == [WEEK_AGO, PREDICTED]


def test_history_chart_has_a_zoom_for_long_windows():
    option = history_chart(_frame(REAL, PREDICTED))

    assert _series_names(option) == [REAL, PREDICTED]
    assert option["dataZoom"]


def test_lines_are_thin_and_gaps_stay_gaps():
    for series in context_chart(_frame(REAL, PREDICTED), 2)["series"]:
        assert series["type"] == "line"
        assert series["lineStyle"]["width"] == 2
        assert series["connectNulls"] is False  # a missing hour is not interpolated


def test_mae_by_hour_chart_bars_live_and_dashes_the_test_reference():
    frame = pd.DataFrame({"Hour": ["00:00", "01:00"], LIVE_MAE: [1.0, None], TEST_MAE: [2.0, 2.0]})

    option = mae_by_hour_chart(frame)

    live, test = option["series"]
    assert (live["type"], live["name"]) == ("bar", LIVE_MAE)
    assert (test["type"], test["name"]) == ("line", TEST_MAE)
    assert test["lineStyle"]["type"] == "dashed"  # a reference, not a third entity colour
    assert option["dataset"]["source"] is frame
