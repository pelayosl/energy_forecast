"""Weather a forecast uses when Open-Meteo is unavailable (step 6.0b): the observed weather of a week earlier.

Open-Meteo limits requests per IP and day, and Render's outbound IP is shared, so its daily quota can be spent by
others. Same-hour weather a week earlier keeps the daily forecast running; the forecast is marked
`weather_source="fallback"` so the dashboard, the explanation and the 08:00 retry can tell.
"""

from datetime import datetime

import pandas as pd

from energy_forecast.domain.schema import HORIZON_HOURS, TIME_COLUMN, WEATHER_COLUMNS

WEEK = pd.Timedelta(hours=168)


def weather_from_last_week(history: pd.DataFrame, origin: datetime) -> pd.DataFrame:
    """`time_utc` = `origin + 1 h ... origin + 24 h` with the `WEATHER_COLUMNS` observed 168 h before each hour.

    Same shape as `WeatherForecastClient.next_hours`. Raises `ValueError` if any of those 24 earlier hours is
    missing from `history` or has a missing weather value.
    """
    origin = pd.Timestamp(origin)
    target = pd.date_range(origin + pd.Timedelta(hours=1), periods=HORIZON_HOURS, freq="h", name=TIME_COLUMN)
    observed = history.set_index(TIME_COLUMN)[WEATHER_COLUMNS]
    week_earlier = observed.reindex(target - WEEK)
    if week_earlier.isna().any().any():
        raise ValueError(f"The observed weather of a week earlier ({week_earlier.index[0].isoformat()} - "
                         f"{week_earlier.index[-1].isoformat()}) is incomplete")
    weather = week_earlier.reset_index(drop=True)
    weather.insert(0, TIME_COLUMN, target)
    return weather
