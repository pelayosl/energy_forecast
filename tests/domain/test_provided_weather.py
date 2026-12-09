"""`weather_for_origin` (step 6.0c): the 24 hours a forecast takes from weather sent with `POST /pipeline/run`."""

import pandas as pd
import pytest

from energy_forecast.domain.errors import ValidationError
from energy_forecast.domain.provided_weather import weather_for_origin
from energy_forecast.domain.schema import HORIZON_HOURS, TIME_COLUMN, WEATHER_COLUMNS

ORIGIN = pd.Timestamp("2026-12-08T18:00:00Z")


def sent(start: pd.Timestamp, hours: int) -> pd.DataFrame:
    """Hourly weather from `start`, each value = its hour index (easy to trace)."""
    frame = pd.DataFrame({TIME_COLUMN: pd.date_range(start, periods=hours, freq="h")})
    for offset, column in enumerate(WEATHER_COLUMNS):
        frame[column] = [float(i * 10 + offset) for i in range(hours)]
    return frame


def test_the_24_hours_after_the_origin_are_taken_and_the_rest_ignored():
    # The CLI sends a wider window: the run ingests first, so the origin can move forward
    weather = sent(ORIGIN - pd.Timedelta(hours=5), 72)

    taken = weather_for_origin(weather, ORIGIN)

    assert list(taken[TIME_COLUMN]) == list(pd.date_range(ORIGIN + pd.Timedelta(hours=1), periods=HORIZON_HOURS,
                                                          freq="h"))
    assert list(taken.columns) == [TIME_COLUMN, *WEATHER_COLUMNS]
    assert taken["temperature_2m"].tolist() == [float(i * 10) for i in range(6, 30)]


def test_times_in_another_zone_or_out_of_order_are_read_as_the_same_instants():
    weather = sent(ORIGIN + pd.Timedelta(hours=1), HORIZON_HOURS).iloc[::-1]
    weather[TIME_COLUMN] = weather[TIME_COLUMN].dt.tz_convert("Europe/Madrid")

    taken = weather_for_origin(weather, ORIGIN)

    assert taken[TIME_COLUMN].iloc[0] == ORIGIN + pd.Timedelta(hours=1)
    assert taken["temperature_2m"].iloc[0] == 0.0


@pytest.mark.parametrize("start_offset_h", [2, -30])  # starts too late · ends before the 24th hour
def test_weather_that_does_not_cover_the_24_hours_is_a_validation_error(start_offset_h):
    weather = sent(ORIGIN + pd.Timedelta(hours=start_offset_h), 40)

    with pytest.raises(ValidationError, match="does not cover"):
        weather_for_origin(weather, ORIGIN)


def test_a_missing_value_is_a_validation_error():
    weather = sent(ORIGIN + pd.Timedelta(hours=1), HORIZON_HOURS)
    weather.loc[3, "precipitation"] = None

    with pytest.raises(ValidationError, match="does not cover"):
        weather_for_origin(weather, ORIGIN)


def test_a_repeated_hour_is_a_validation_error():
    weather = sent(ORIGIN + pd.Timedelta(hours=1), HORIZON_HOURS + 1)
    weather.loc[HORIZON_HOURS, TIME_COLUMN] = weather.loc[0, TIME_COLUMN]

    with pytest.raises(ValidationError, match="more than once"):
        weather_for_origin(weather, ORIGIN)
