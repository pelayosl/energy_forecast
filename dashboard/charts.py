"""ECharts options for `st.echarts_chart` (pure dicts, unit-tested).

Every chart draws real demand first and the prediction second, so each keeps its colour on every chart (the
palette is in `.streamlit/config.toml`). The x axis is a category axis of Madrid-time labels (see `shaping.py`).
"""

from typing import Any

import pandas as pd

from dashboard.shaping import HOUR

MW_FORMAT = "%,d MW"


def _line(column: str) -> dict[str, Any]:
    return {
        "type": "line",
        "name": column,
        "encode": {"x": HOUR, "y": column},
        "showSymbol": False,
        "lineStyle": {"width": 2},
        "connectNulls": False,
    }


def _base(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "dataset": {"source": frame},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": MW_FORMAT},
        "grid": {"left": 8, "right": 16, "top": 40, "bottom": 8, "containLabel": True},
        "xAxis": {"type": "category", "boundaryGap": False},
        "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "%,d"}, "name": "MW"},
        "series": [_line(column) for column in frame.columns if column != HOUR],
    }


def context_chart(frame: pd.DataFrame, forecast_hours: int) -> dict[str, Any]:
    """The week before the origin and the forecast (the last `forecast_hours` rows), with the forecast shaded."""
    option = _base(frame)
    # Row positions: on a category axis a number is a position, which also works if two labels were equal
    option["series"][-1]["markArea"] = {
        "data": [[{"xAxis": len(frame) - forecast_hours, "name": "Forecast"}, {"xAxis": len(frame) - 1}]],
        "label": {"position": "top"},
    }
    return option


def week_ago_chart(frame: pd.DataFrame) -> dict[str, Any]:
    """The 24 forecast hours next to the same hours one week earlier."""
    return _base(frame)


def history_chart(frame: pd.DataFrame) -> dict[str, Any]:
    """Real demand and stored predictions over a chosen window (up to 31 days), with a zoom slider."""
    option = _base(frame)
    option["dataZoom"] = [{"type": "inside"}, {"type": "slider", "height": 20, "bottom": 8}]
    option["grid"]["bottom"] = 40
    return option


REFERENCE_GRAY = "#8a8a8a"  # neutral, readable on the light and the dark surface


def mae_by_hour_chart(frame: pd.DataFrame) -> dict[str, Any]:
    """Live MAE per local hour as bars, the model's test MAE per hour as a dashed grey reference line."""
    live, test = (column for column in frame.columns if column != "Hour")
    return {
        "dataset": {"source": frame},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": MW_FORMAT},
        "grid": {"left": 8, "right": 16, "top": 40, "bottom": 8, "containLabel": True},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "%,d"}, "name": "MW"},
        "series": [
            {"type": "bar", "name": live, "encode": {"x": "Hour", "y": live}},
            {"type": "line", "name": test, "encode": {"x": "Hour", "y": test}, "showSymbol": False,
             "lineStyle": {"type": "dashed", "width": 2, "color": REFERENCE_GRAY},
             "itemStyle": {"color": REFERENCE_GRAY}},
        ],
    }
