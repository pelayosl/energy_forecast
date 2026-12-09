"""`weather_from_last_week` (step 6.0b): the weather a forecast uses when Open-Meteo is unavailable."""

import pandas as pd
import pytest

from energy_forecast.domain.schema import HORIZON_HOURS, TIME_COLUMN, WEATHER_COLUMNS
from energy_forecast.domain.weather_fallback import weather_from_last_week

ORIGIN = pd.Timestamp("2026-12-08T18:00:00Z")


def history(hours: int = 336) -> pd.DataFrame:
    """Hourly observations up to `ORIGIN`, each weather value = its hour index (easy to trace)."""
    times = pd.date_range(end=ORIGIN, periods=hours, freq="h")
    frame = pd.DataFrame({TIME_COLUMN: times})
    for offset, column in enumerate(WEATHER_COLUMNS):
        frame[column] = [float(i * 10 + offset) for i in range(hours)]
    return frame


def test_the_next_24_hours_get_the_observed_weather_of_the_same_hours_a_week_earlier():
    observed = history()

    weather = weather_from_last_week(observed, ORIGIN)

    assert list(weather[TIME_COLUMN]) == list(pd.date_range(ORIGIN + pd.Timedelta(hours=1), periods=HORIZON_HOURS,
                                                            freq="h"))
    week_earlier = observed.set_index(TIME_COLUMN).loc[weather[TIME_COLUMN] - pd.Timedelta(hours=168)]
    for column in WEATHER_COLUMNS:
        assert weather[column].tolist() == week_earlier[column].tolist()


def test_a_missing_hour_a_week_earlier_is_an_error():
    observed = history()
    observed = observed[observed[TIME_COLUMN] != ORIGIN - pd.Timedelta(hours=150)]

    with pytest.raises(ValueError, match="week earlier"):
        weather_from_last_week(observed, ORIGIN)


def test_a_missing_value_a_week_earlier_is_an_error():
    observed = history()
    observed.loc[observed[TIME_COLUMN] == ORIGIN - pd.Timedelta(hours=150), "precipitation"] = None

    with pytest.raises(ValueError, match="week earlier"):
        weather_from_last_week(observed, ORIGIN)
