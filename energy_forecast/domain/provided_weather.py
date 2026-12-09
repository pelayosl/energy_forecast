"""Weather sent with `POST /pipeline/run` (step 6.0c): Open-Meteo's forecast fetched by the operator from another IP.

When Open-Meteo refuses Render's shared IP (daily quota), the operator runs `forecast_from_here`, which fetches the
weather from their own machine and sends a window wider than 24 h: the run ingests first, so its origin can move
forward. This module takes the 24 hours the forecast needs from that window.
"""

from datetime import datetime

import pandas as pd

from energy_forecast.domain.errors import ValidationError
from energy_forecast.domain.schema import HORIZON_HOURS, TIME_COLUMN, WEATHER_COLUMNS


def weather_for_origin(weather: pd.DataFrame, origin: datetime) -> pd.DataFrame:
    """`time_utc` = `origin + 1 h ... origin + 24 h` with their `WEATHER_COLUMNS` from `weather`; other hours are
    ignored. Same shape as `WeatherForecastClient.next_hours`.

    Raises `ValidationError` if an hour appears more than once, or if any of the 24 hours is missing or has a
    missing value (the message says which window was needed, so the operator can send it again).
    """
    origin = pd.Timestamp(origin).tz_convert("UTC")
    target = pd.date_range(origin + pd.Timedelta(hours=1), periods=HORIZON_HOURS, freq="h", name=TIME_COLUMN)
    times = pd.to_datetime(weather[TIME_COLUMN], utc=True)
    if times.duplicated().any():
        raise ValidationError(f"The weather sent has hours more than once: {sorted(times[times.duplicated()])[0]}")
    taken = weather[WEATHER_COLUMNS].set_axis(times).reindex(target)
    if taken.isna().any().any():
        raise ValidationError(f"The weather sent does not cover the forecast hours {target[0].isoformat()} - "
                              f"{target[-1].isoformat()} with every value: send it again for that window")
    return taken.rename_axis(TIME_COLUMN).reset_index()[[TIME_COLUMN, *WEATHER_COLUMNS]]
