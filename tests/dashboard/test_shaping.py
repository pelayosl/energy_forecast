"""Data shaping of the product view: pure functions, no Streamlit (DEVELOPMENT_PLAN 3.2)."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from dashboard.shaping import (
    HOUR,
    MAX_HISTORY_DAYS,
    PREDICTED,
    REAL,
    WEEK_AGO,
    context_frame,
    forecast_summary,
    history_frame,
    history_mae,
    history_window,
    hour_label,
    provider_badge,
    weather_badge,
    week_ago_frame,
)
from energy_forecast.domain.models import Forecast, History, HistoryHour, HourlyPrediction

UTC = timezone.utc
# 19:00 UTC = 21:00 in Madrid (summer time, UTC+2)
ORIGIN = datetime(2026, 7, 8, 19, tzinfo=UTC)
HOUR_ = timedelta(hours=1)
WEEK = timedelta(days=7)


def _forecast(values=None) -> Forecast:
    values = values or [30_000.0 + 100 * i for i in range(24)]
    return Forecast(
        origin=ORIGIN, model_version="hgb-test",
        predictions=tuple(HourlyPrediction(time_utc=ORIGIN + (i + 1) * HOUR_, predicted_mw=v)
                          for i, v in enumerate(values)),
        explanation="Text", provider="mock",
    )


def _history(start: datetime, end: datetime, load=lambda t: 25_000.0, predicted=lambda t: None) -> History:
    hours, t = [], start
    while t <= end:
        hours.append(HistoryHour(time_utc=t, load_mw=load(t), predicted_mw=predicted(t)))
        t += HOUR_
    return History(start=start, end=end, hours=tuple(hours))


def test_hour_label_is_madrid_time():
    assert hour_label(ORIGIN) == "Wed 08 Jul 21:00"
    assert hour_label(datetime(2026, 1, 8, 19, tzinfo=UTC)) == "Thu 08 Jan 20:00"  # winter: UTC+1


def test_context_frame_joins_the_week_before_and_the_forecast():
    history = _history(ORIGIN - WEEK, ORIGIN, predicted=lambda t: 24_000.0)

    frame = context_frame(history, _forecast())

    assert list(frame.columns) == [HOUR, REAL, PREDICTED]
    assert len(frame) == 7 * 24 + 1 + 24
    assert frame[HOUR].iloc[0] == hour_label(ORIGIN - WEEK)
    assert frame[HOUR].iloc[-1] == hour_label(ORIGIN + 24 * HOUR_)
    # Up to the origin: past predictions; after it: the forecast shown, not whatever history says
    assert frame[PREDICTED].iloc[7 * 24] == 24_000.0
    assert frame[PREDICTED].iloc[7 * 24 + 1] == 30_000.0
    assert frame[REAL].iloc[7 * 24 + 1:].isna().all()  # future demand is unknown


def test_context_frame_keeps_known_demand_after_an_old_origin():
    history = _history(ORIGIN - WEEK, ORIGIN + 3 * HOUR_)

    frame = context_frame(history, _forecast())

    assert frame[REAL].iloc[7 * 24 + 1: 7 * 24 + 4].tolist() == [25_000.0] * 3


def test_context_frame_drops_history_predictions_after_the_origin():
    """A newer forecast may have predicted those hours: the chart shows the one in the cards."""
    history = _history(ORIGIN - WEEK, ORIGIN + 24 * HOUR_, load=lambda t: None, predicted=lambda t: 1.0)

    frame = context_frame(history, _forecast())

    assert (frame[PREDICTED].iloc[7 * 24 + 1:] >= 30_000.0).all()


def test_week_ago_frame_pairs_each_forecast_hour_with_the_same_hour_a_week_earlier():
    history = _history(ORIGIN - WEEK, ORIGIN, load=lambda t: float(t.hour))

    frame = week_ago_frame(history, _forecast())

    assert list(frame.columns) == [HOUR, WEEK_AGO, PREDICTED]
    assert len(frame) == 24
    assert frame[HOUR].iloc[0] == "Wed 22:00"
    assert frame[WEEK_AGO].iloc[0] == 20.0  # 20:00 UTC a week earlier
    assert frame[PREDICTED].iloc[0] == 30_000.0


def test_week_ago_frame_with_missing_hours_has_gaps():
    frame = week_ago_frame(_history(ORIGIN - WEEK, ORIGIN - WEEK + 2 * HOUR_), _forecast())

    assert frame[WEEK_AGO].notna().sum() == 2


def test_a_week_earlier_is_the_same_madrid_hour_across_a_dst_change():
    """Summer time started on 2026-03-29: 10:00 CEST on the 31st is compared with 10:00 CET on the 24th."""
    origin = datetime(2026, 3, 31, 7, tzinfo=UTC)
    forecast = Forecast(origin=origin, model_version="m", predictions=tuple(
        HourlyPrediction(time_utc=origin + (i + 1) * HOUR_, predicted_mw=1.0) for i in range(24)))
    history = _history(origin - WEEK, origin, load=lambda t: float(t.hour))

    frame = week_ago_frame(history, forecast)

    assert frame[HOUR].iloc[0] == "Tue 10:00"
    assert frame[WEEK_AGO].iloc[0] == 9.0  # 10:00 CET = 09:00 UTC
    assert forecast_summary(forecast, history).total_week_ago_mwh is not None


def test_labels_stay_unique_when_the_clocks_go_back():
    """2026-10-25: 02:00 happens twice in Madrid; a category axis would merge equal labels."""
    origin = datetime(2026, 10, 24, 23, tzinfo=UTC)
    history = _history(origin - 2 * HOUR_, origin + 3 * HOUR_)

    labels = history_frame(history)[HOUR].tolist()

    assert len(set(labels)) == len(labels)
    assert "Sun 25 Oct 02:00 CEST" in labels and "Sun 25 Oct 02:00 CET" in labels
    assert "Sun 25 Oct 01:00" in labels  # only the repeated hour gets the suffix


def test_forecast_summary_finds_peak_and_valley_and_compares_with_last_week():
    values = [30_000.0] * 24
    values[5], values[10] = 40_000.0, 20_000.0
    history = _history(ORIGIN - WEEK, ORIGIN, load=lambda t: 25_000.0)

    summary = forecast_summary(_forecast(values), history)

    assert summary.peak.mw == 40_000.0
    assert summary.peak.label == hour_label(ORIGIN + 6 * HOUR_)
    assert summary.peak.change_pct == pytest.approx(60.0)
    assert summary.valley.mw == 20_000.0
    assert summary.valley.change_pct == pytest.approx(-20.0)
    assert summary.total_mwh == sum(values)
    assert summary.total_change_pct == pytest.approx((sum(values) / (24 * 25_000.0) - 1) * 100)


def test_forecast_summary_without_last_week_has_no_changes():
    summary = forecast_summary(_forecast(), _history(ORIGIN - HOUR_, ORIGIN))

    assert summary.peak.change_pct is None
    assert summary.total_change_pct is None


def test_history_window_is_local_midnight_to_local_23h():
    start, end = history_window(date(2026, 7, 1), date(2026, 7, 7))

    assert start == datetime(2026, 6, 30, 22, tzinfo=UTC)
    assert end == datetime(2026, 7, 7, 21, tzinfo=UTC)


def test_history_window_accepts_the_api_maximum_across_a_dst_change():
    start, end = history_window(date(2026, 10, 1), date(2026, 10, 1) + timedelta(days=MAX_HISTORY_DAYS - 1))

    assert end - start <= timedelta(days=MAX_HISTORY_DAYS)


@pytest.mark.parametrize("first, last", [(date(2026, 7, 1), date(2026, 8, 1)), (date(2026, 7, 2), date(2026, 7, 1))])
def test_history_window_rejects_too_long_or_reversed_ranges(first, last):
    with pytest.raises(ValueError):
        history_window(first, last)


def test_history_frame_and_mae():
    history = _history(ORIGIN, ORIGIN + 3 * HOUR_, load=lambda t: 100.0,
                       predicted=lambda t: None if t == ORIGIN else 110.0)

    frame = history_frame(history)

    assert list(frame.columns) == [HOUR, REAL, PREDICTED]
    assert len(frame) == 4
    assert history_mae(history) == pytest.approx(10.0)


def test_history_mae_without_verified_hours_is_none():
    assert history_mae(_history(ORIGIN, ORIGIN + HOUR_)) is None


@pytest.mark.parametrize("provider, color", [("nvidia", "green"), ("mock", "gray"), ("mock-fallback", "orange"),
                                             (None, "gray"), ("other", "gray")])
def test_provider_badge(provider, color):
    label, badge_color, icon = provider_badge(provider, "meta/model")

    assert badge_color == color
    assert icon.startswith(":material/")
    if provider == "nvidia":
        assert "meta/model" in label
    if provider == "mock-fallback":
        assert "failed" in label


@pytest.mark.parametrize("source", ["open-meteo", "provided", None])  # provided: Open-Meteo's, from another IP
def test_no_weather_badge_with_open_meteo_weather(source):
    # None: forecasts stored before step 6.0b, all made with Open-Meteo
    assert weather_badge(source) is None


def test_weather_badge_warns_about_last_weeks_weather():
    label, color, icon = weather_badge("fallback")

    assert color == "orange"
    assert "week earlier" in label
    assert icon.startswith(":material/")


def test_frames_have_no_timezone_columns():
    """Arrow + ECharts would show datetimes in the browser's time zone: labels are strings."""
    frame = context_frame(_history(ORIGIN - WEEK, ORIGIN), _forecast())

    assert pd.api.types.is_string_dtype(frame[HOUR]) or frame[HOUR].dtype == object
