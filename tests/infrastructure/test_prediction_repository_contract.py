"""Contract tests: `SqlPredictionRepository` and `InMemoryPredictionRepository` must behave the same way."""

from datetime import datetime, timedelta, timezone

import pytest

from energy_forecast.domain.models import Forecast, ForecastSummary, HourlyPrediction
from energy_forecast.domain.schema import HORIZON_HOURS
from energy_forecast.infrastructure.repositories import PREDICTION_COLUMNS, SqlPredictionRepository
from tests.conftest import SQL_BACKENDS, make_sql_engine
from tests.fakes import InMemoryPredictionRepository

ORIGIN = datetime(2026, 11, 12, 0, 0, tzinfo=timezone.utc)


def make_forecast(origin: datetime = ORIGIN, model_version: str = "hgb-test") -> Forecast:
    predictions = tuple(
        HourlyPrediction(time_utc=origin + timedelta(hours=hour), predicted_mw=30_000.0 + hour)
        for hour in range(1, HORIZON_HOURS + 1)
    )
    return Forecast(origin=origin, predictions=predictions, model_version=model_version)


@pytest.fixture(params=[*SQL_BACKENDS, "memory"])
def repo(request, tmp_path):
    if request.param == "memory":
        yield InMemoryPredictionRepository()
        return
    engine = make_sql_engine(request.param, tmp_path)
    yield SqlPredictionRepository(engine)
    engine.dispose()


def test_saved_predictions_are_returned_in_range(repo):
    repo.save(make_forecast())

    stored = repo.between(ORIGIN, ORIGIN + timedelta(hours=HORIZON_HOURS))

    assert list(stored.columns) == PREDICTION_COLUMNS
    assert len(stored) == HORIZON_HOURS
    assert stored["predicted_mw"].iloc[0] == pytest.approx(30_001.0)
    assert (stored["model_version"] == "hgb-test").all()
    assert str(stored["target_time_utc"].dt.tz) == "UTC"


def test_between_bounds_are_inclusive(repo):
    repo.save(make_forecast())
    first = ORIGIN + timedelta(hours=1)

    stored = repo.between(first, first + timedelta(hours=2))

    assert len(stored) == 3


def test_each_save_gets_its_own_run_id(repo):
    first = repo.save(make_forecast())
    second = repo.save(make_forecast(model_version="hgb-test-2"))

    stored = repo.between(ORIGIN, ORIGIN + timedelta(days=1))

    assert first != second
    assert set(stored["run_id"]) == {first, second}
    assert len(stored) == 2 * HORIZON_HOURS


def test_between_without_predictions_is_empty(repo):
    stored = repo.between(ORIGIN, ORIGIN + timedelta(days=1))

    assert stored.empty
    assert list(stored.columns) == PREDICTION_COLUMNS


def test_latest_without_forecasts_is_none(repo):
    assert repo.latest() is None


def test_latest_returns_the_most_recent_run(repo):
    repo.save(make_forecast())
    newer = make_forecast(origin=ORIGIN + timedelta(hours=1), model_version="hgb-test-2")
    repo.save(newer)

    assert repo.latest() == newer


@pytest.mark.parametrize("source", ["open-meteo", "fallback"])
def test_the_weather_source_is_stored_with_the_run(repo, source):
    # Step 6.0b: a forecast made with last week's weather says so after it is read back
    forecast = make_forecast().model_copy(update={"weather_source": source})
    run_id = repo.save(forecast)
    repo.save_explanation(run_id, "Text.", provider="mock", ai_model=None)

    assert repo.latest().weather_source == source


def test_a_run_saved_without_a_weather_source_reads_none(repo):
    # Forecasts stored before step 6.0b have no row in the new table
    repo.save(make_forecast())

    assert repo.latest().weather_source is None


def test_latest_of_a_run_without_explanation_has_no_explanation(repo):
    repo.save(make_forecast())

    latest = repo.latest()

    assert latest == make_forecast()
    assert (latest.explanation, latest.provider, latest.ai_model) == (None, None, None)


def test_latest_includes_the_saved_explanation(repo):
    run_id = repo.save(make_forecast())

    repo.save_explanation(run_id, "Demand peaks at 21:00.", provider="nvidia", ai_model="owner/model")

    assert repo.latest() == make_forecast().model_copy(
        update={"explanation": "Demand peaks at 21:00.", "provider": "nvidia", "ai_model": "owner/model"}
    )


def test_saving_an_explanation_again_replaces_it(repo):
    run_id = repo.save(make_forecast())
    repo.save_explanation(run_id, "First text.", provider="mock", ai_model=None)

    repo.save_explanation(run_id, "Second text.", provider="nvidia", ai_model="owner/model")

    latest = repo.latest()
    assert (latest.explanation, latest.provider, latest.ai_model) == ("Second text.", "nvidia", "owner/model")


def test_explanation_of_an_unknown_run_is_rejected(repo):
    with pytest.raises(ValueError, match="Unknown run_id"):
        repo.save_explanation("does-not-exist", "Text.", provider="mock", ai_model=None)


def test_latest_times_are_utc(repo):
    repo.save(make_forecast())

    latest = repo.latest()

    assert latest.origin.utcoffset() == timedelta(0)
    assert all(p.time_utc.utcoffset() == timedelta(0) for p in latest.predictions)


def test_latest_run_without_forecasts_is_none(repo):
    assert repo.latest_run() is None
    assert repo.latest_run(ORIGIN) is None


def test_latest_run_gives_the_run_id_to_store_an_explanation(repo):
    run_id = repo.save(make_forecast())

    saved = repo.latest_run()

    assert saved.run_id == run_id
    assert saved.forecast == make_forecast()


def test_latest_run_for_an_origin_skips_newer_runs_of_other_origins(repo):
    wanted = repo.save(make_forecast(model_version="first-of-origin"))
    rerun = repo.save(make_forecast(model_version="rerun-of-origin"))
    repo.save(make_forecast(origin=ORIGIN + timedelta(hours=1)))

    saved = repo.latest_run(ORIGIN)

    assert saved.run_id == rerun != wanted  # the latest run of that origin
    assert saved.forecast.model_version == "rerun-of-origin"


def test_latest_run_for_an_origin_without_runs_is_none(repo):
    repo.save(make_forecast())

    assert repo.latest_run(ORIGIN - timedelta(hours=1)) is None


def make_summary() -> ForecastSummary:
    madrid = timezone(timedelta(hours=1))
    start = ORIGIN.astimezone(madrid) + timedelta(hours=1)
    return ForecastSummary(
        period_start_local=start,
        period_end_local=start + timedelta(hours=HORIZON_HOURS - 1),
        peak_time_local=start + timedelta(hours=20),
        peak_mw=30_024.0,
        valley_time_local=start + timedelta(hours=3),
        valley_mw=30_001.0,
        mean_mw=30_012.5,
        change_vs_last_week_pct=-3.4,
        mean_temperature_c=11.2,
        is_holiday=False,
        is_weekend=True,
        model_mae_mw=640.0,
    )


def test_the_summary_saved_with_a_run_is_returned_unchanged(repo):
    repo.save(make_forecast(), make_summary())

    saved = repo.latest_run()

    assert saved.summary == make_summary()
    assert saved.summary.period_start_local.utcoffset() == timedelta(hours=1)  # local times keep their offset


def test_a_run_saved_without_summary_has_none(repo):
    repo.save(make_forecast())

    assert repo.latest_run().summary is None


def test_saving_an_explanation_keeps_the_summary(repo):
    run_id = repo.save(make_forecast(), make_summary())

    repo.save_explanation(run_id, "Text.", provider="mock", ai_model=None)

    assert repo.latest_run().summary == make_summary()
