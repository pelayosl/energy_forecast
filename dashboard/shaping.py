"""Turns API contracts into what the product view shows: pure functions, no Streamlit, unit-tested.

Hours are always shown in Madrid time (decided by the user): the demand is Spain's and the model's features use
that clock. Charts get the hour as a text label, not a datetime: ECharts would draw datetimes in the browser's
time zone.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from energy_forecast.domain.models import Forecast, History

LOCAL_TIMEZONE = ZoneInfo("Europe/Madrid")
WEEK = timedelta(days=7)
MAX_HISTORY_DAYS = 31  # longest window `GET /history` accepts

# Column names are also the chart series names
HOUR = "Hour"
REAL = "Real demand"
PREDICTED = "Predicted"
WEEK_AGO = "Real demand a week earlier"


def hour_label(moment: datetime, fmt: str = "%a %d %b %H:%M") -> str:
    return moment.astimezone(LOCAL_TIMEZONE).strftime(fmt)


def week_earlier(moment: datetime) -> datetime:
    """The same Madrid wall-clock hour one week earlier (in UTC): 168 h, or 167/169 h across a clock change."""
    return (moment.astimezone(LOCAL_TIMEZONE) - WEEK).astimezone(timezone.utc)


def context_frame(history: History, forecast: Forecast) -> pd.DataFrame:
    """The week before the origin and the forecast after it: real demand, then the predictions for each hour.

    Up to the origin, the predictions stored for those hours (how earlier forecasts tracked reality); after it,
    this forecast's own values, even if a newer forecast predicted those hours too.
    """
    rows: dict[datetime, list[float | None]] = {
        hour.time_utc: [hour.load_mw, hour.predicted_mw if hour.time_utc <= forecast.origin else None]
        for hour in history.hours
    }
    for prediction in forecast.predictions:
        rows.setdefault(prediction.time_utc, [None, None])[1] = prediction.predicted_mw
    return _labelled(rows, [REAL, PREDICTED])


def week_ago_frame(history: History, forecast: Forecast) -> pd.DataFrame:
    """Each forecast hour next to the real demand of the same hour one week earlier."""
    real = {hour.time_utc: hour.load_mw for hour in history.hours}
    rows = {p.time_utc: [real.get(week_earlier(p.time_utc)), p.predicted_mw] for p in forecast.predictions}
    return _labelled(rows, [WEEK_AGO, PREDICTED], fmt="%a %H:%M")


def history_frame(history: History) -> pd.DataFrame:
    return _labelled({hour.time_utc: [hour.load_mw, hour.predicted_mw] for hour in history.hours}, [REAL, PREDICTED])


def history_mae(history: History) -> float | None:
    """Mean absolute error of the hours with both a real value and a prediction; `None` if there are none."""
    errors = [abs(h.predicted_mw - h.load_mw) for h in history.hours
              if h.load_mw is not None and h.predicted_mw is not None]
    return sum(errors) / len(errors) if errors else None


def _labelled(rows: dict[datetime, list[float | None]], columns: list[str],
              fmt: str = "%a %d %b %H:%M") -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=columns, dtype=float).sort_index()
    labels = pd.Series([hour_label(moment, fmt) for moment in frame.index])
    # The hour repeated when the clocks go back gets its zone (CEST / CET): a category axis merges equal labels
    repeated = labels.duplicated(keep=False).to_numpy()
    labels[repeated] = [hour_label(moment, f"{fmt} %Z") for moment in frame.index[repeated]]
    frame.insert(0, HOUR, labels.to_numpy())
    return frame.reset_index(drop=True)


@dataclass(frozen=True)
class HourValue:
    label: str  # Madrid time
    mw: float
    week_ago_mw: float | None

    @property
    def change_pct(self) -> float | None:
        return _change_pct(self.mw, self.week_ago_mw)


@dataclass(frozen=True)
class ForecastSummary:
    peak: HourValue
    valley: HourValue
    total_mwh: float  # 24 hourly averages in MW = MWh
    total_week_ago_mwh: float | None  # `None` if any of those hours is unknown

    @property
    def total_change_pct(self) -> float | None:
        return _change_pct(self.total_mwh, self.total_week_ago_mwh)


def forecast_summary(forecast: Forecast, history: History) -> ForecastSummary:
    """Peak, valley and total of the 24 h, each next to the same hours one week earlier (from `history`)."""
    real = {hour.time_utc: hour.load_mw for hour in history.hours}

    def value(prediction) -> HourValue:
        return HourValue(hour_label(prediction.time_utc), prediction.predicted_mw,
                         real.get(week_earlier(prediction.time_utc)))

    week_ago = [real.get(week_earlier(p.time_utc)) for p in forecast.predictions]
    return ForecastSummary(
        peak=value(max(forecast.predictions, key=lambda p: p.predicted_mw)),
        valley=value(min(forecast.predictions, key=lambda p: p.predicted_mw)),
        total_mwh=sum(p.predicted_mw for p in forecast.predictions),
        total_week_ago_mwh=None if None in week_ago else sum(week_ago),
    )


def _change_pct(value: float, reference: float | None) -> float | None:
    return None if not reference else (value / reference - 1) * 100


def history_window(first: date, last: date) -> tuple[datetime, datetime]:
    """Local days `first`..`last` (inclusive) → UTC `start`/`end` for `GET /history` (00:00 to 23:00 local)."""
    if last < first:
        raise ValueError("The end date must not be before the start date")
    if (last - first).days >= MAX_HISTORY_DAYS:
        raise ValueError(f"Pick at most {MAX_HISTORY_DAYS} days")
    start = datetime.combine(first, time(0), LOCAL_TIMEZONE)
    end = datetime.combine(last, time(23), LOCAL_TIMEZONE)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def weather_badge(weather_source: str | None) -> tuple[str, str, str] | None:
    """`(label, colour, icon)` for `st.badge` when the forecast did not use Open-Meteo's weather (step 6.0b)."""
    if weather_source == "fallback":
        return "Weather forecast unavailable: observed weather of a week earlier", "orange", ":material/cloud_off:"
    return None


def provider_badge(provider: str | None, ai_model: str | None) -> tuple[str, str, str]:
    """`(label, colour, icon)` for `st.badge`: who wrote the explanation."""
    if provider == "nvidia":
        return f"NVIDIA · {ai_model or 'unknown model'}", "green", ":material/smart_toy:"
    if provider == "mock-fallback":
        return "Mock text: the AI provider failed", "orange", ":material/warning:"
    if provider == "mock":
        return "Mock text (no AI provider configured)", "gray", ":material/science:"
    return provider or "No explanation", "gray", ":material/help:"
