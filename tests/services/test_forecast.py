"""Tests of `ForecastService` with fakes (no network or database)."""

from datetime import timedelta

import pytest

from energy_forecast.domain.errors import (
    ExternalServiceError,
    ExternalTimeoutError,
    ForecastNotFoundError,
    InsufficientHistoryError,
    ModelNotFoundError,
    OriginOutOfRangeError,
    SummaryNotStoredError,
    ValidationError,
)
from energy_forecast.domain.schema import HORIZON_HOURS, MIN_HISTORY_HOURS
from energy_forecast.domain.validator import validate_observations
from energy_forecast.infrastructure.model_store import StoredModel
from energy_forecast.services.forecast import FALLBACK_PROVIDER, ForecastService
from tests.conftest import FORECAST_ORIGIN, FORECAST_TEMPERATURE_C
from tests.fakes import (
    FailingAIClient,
    FakeAIClient,
    FakeModelStore,
    FakeWeatherForecastClient,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
)

MODEL_VERSION = "hgb-test-v1"
# The shape of the metrics that `train` saves with the model (only the fields the explanation reads)
SAVED_METRICS = {"best_model": "hgb", "metrics": {"hgb": {"mae": 640.4, "rmse": 930.0, "mape": 2.3}}}


@pytest.fixture
def observations(hourly_observations) -> InMemoryObservationRepository:
    repository = InMemoryObservationRepository()
    repository.upsert(validate_observations(hourly_observations)[0])
    return repository


@pytest.fixture
def store(small_trained_model) -> FakeModelStore:
    return FakeModelStore(StoredModel(model=small_trained_model, version=MODEL_VERSION, metrics=SAVED_METRICS))


@pytest.fixture
def weather(weather_forecast_24h) -> FakeWeatherForecastClient:
    return FakeWeatherForecastClient(weather_forecast_24h)


@pytest.fixture
def predictions() -> InMemoryPredictionRepository:
    return InMemoryPredictionRepository()


@pytest.fixture
def runs() -> InMemoryPipelineRunRepository:
    return InMemoryPipelineRunRepository()


@pytest.fixture
def service(observations, weather, store, predictions, runs) -> ForecastService:
    return ForecastService(observations, weather, store, predictions, runs)


def test_forecast_returns_24_predictions_and_saves_them(service, predictions):
    forecast = service.forecast()

    assert len(forecast.predictions) == HORIZON_HOURS
    assert forecast.model_version == MODEL_VERSION
    assert len(predictions.saved) == 1
    assert predictions.saved[0].predictions == forecast.predictions


def test_default_origin_is_the_last_hour_with_known_demand(service, weather):
    forecast = service.forecast()

    assert forecast.origin == FORECAST_ORIGIN
    assert weather.origins == [FORECAST_ORIGIN]
    assert forecast.predictions[0].time_utc == FORECAST_ORIGIN + timedelta(hours=1)


def test_explicit_origin_is_used(service, weather):
    origin = FORECAST_ORIGIN - timedelta(hours=10)

    forecast = service.forecast(origin=origin)

    assert forecast.origin == origin
    assert weather.origins == [origin]


def test_forecast_values_are_the_model_output(service, small_trained_model):
    forecast = service.forecast()

    assert all(prediction.predicted_mw > 0 for prediction in forecast.predictions)
    assert len({prediction.predicted_mw for prediction in forecast.predictions}) > 1  # depends on the hour


def test_forecast_run_is_recorded(service, runs):
    service.forecast()

    run = runs.get("run-1")
    assert (run["kind"], run["status"], run["rows"]) == ("forecast", "ok", HORIZON_HOURS)


def test_forecast_without_model_raises_before_calling_the_weather_service(observations, weather, predictions, runs):
    service = ForecastService(observations, weather, FakeModelStore(None), predictions, runs)

    with pytest.raises(ModelNotFoundError):
        service.forecast()

    assert weather.origins == []  # no network call when there is no model
    assert runs.get("run-1")["status"] == "error"


def test_forecast_without_observations_raises(store, weather, predictions, runs):
    service = ForecastService(InMemoryObservationRepository(), weather, store, predictions, runs)

    with pytest.raises(InsufficientHistoryError, match="run `ingest` first"):
        service.forecast()


def test_origin_without_enough_history_raises(service, predictions, runs):
    too_early = FORECAST_ORIGIN - timedelta(hours=HORIZON_HOURS + MIN_HISTORY_HOURS)

    with pytest.raises(InsufficientHistoryError):
        service.forecast(origin=too_early)

    assert predictions.saved == []
    assert "InsufficientHistoryError" in runs.get("run-1")["error"]


def test_history_is_checked_before_calling_the_weather_service(service, weather):
    """Not enough history is the caller's problem (422): Open-Meteo must not be asked first, or its own failure
    (e.g. an origin outside its window) would hide it behind a 502."""
    too_early = FORECAST_ORIGIN - timedelta(hours=HORIZON_HOURS + MIN_HISTORY_HOURS)

    with pytest.raises(InsufficientHistoryError):
        service.forecast(origin=too_early)

    assert weather.origins == []


def test_origin_after_the_last_observation_raises(service):
    with pytest.raises(InsufficientHistoryError):
        service.forecast(origin=FORECAST_ORIGIN + timedelta(hours=5))


# ---------------------------------------------------------------- weather fallback (step 6.0b)


def test_a_forecast_with_open_meteo_says_so(service, predictions):
    forecast = service.forecast()

    assert forecast.weather_source == "open-meteo"
    assert predictions.saved[0].weather_source == "open-meteo"
    assert predictions.summaries[0].weather_source == "open-meteo"


@pytest.mark.parametrize("error", [ExternalServiceError("Open-Meteo answered 429: Daily API request limit exceeded"),
                                   ExternalTimeoutError("Open-Meteo did not answer in 10 s")])
def test_an_open_meteo_failure_falls_back_to_last_weeks_weather(observations, store, predictions, runs, error,
                                                                 caplog):
    # Open-Meteo limits Render's shared IP per day: the forecast is made anyway, and says how
    service = ForecastService(observations, FakeWeatherForecastClient(error=error), store, predictions, runs)

    forecast = service.forecast()

    assert forecast.weather_source == "fallback"
    assert len(forecast.predictions) == HORIZON_HOURS
    assert predictions.saved[0].weather_source == "fallback"
    assert predictions.summaries[0].weather_source == "fallback"  # so the explanation can say it
    assert runs.get("run-1")["status"] == "ok"
    assert "observed weather of a week earlier" in caplog.text


def test_the_fallback_uses_the_observed_weather_168_hours_earlier(observations, store, predictions, runs):
    failing = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 503"))
    fallback = ForecastService(observations, failing, store, predictions, runs).forecast(explain=False)
    week_ago = observations.last_hours(MIN_HISTORY_HOURS, until=FORECAST_ORIGIN)
    week_ago = week_ago.set_index("time_utc")
    lagged = week_ago.loc[[p.time_utc - timedelta(hours=168) for p in fallback.predictions]].reset_index()
    replay = FakeWeatherForecastClient(lagged)

    same_weather = ForecastService(observations, replay, store, predictions, runs).forecast(explain=False)

    assert same_weather.predictions == fallback.predictions


def test_without_last_weeks_weather_the_open_meteo_error_is_raised(hourly_observations, store, predictions, runs):
    frame = hourly_observations.copy()
    frame.loc[len(frame) - 168 + 5, "temperature_2m"] = None  # one hour of the week before the forecast
    observations = InMemoryObservationRepository()
    observations.upsert(validate_observations(frame)[0])
    weather = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 503"))
    service = ForecastService(observations, weather, store, predictions, runs)

    with pytest.raises(ExternalServiceError, match="Open-Meteo answered 503"):
        service.forecast()

    assert predictions.saved == []
    assert runs.get("run-1")["status"] == "error"


def test_an_origin_open_meteo_does_not_serve_is_not_hidden_by_the_fallback(observations, store, predictions, runs):
    # A caller error (422), not an outage: the fallback would forecast an origin the API refuses elsewhere
    weather = FakeWeatherForecastClient(error=OriginOutOfRangeError("Open-Meteo only serves the last 92 days"))
    service = ForecastService(observations, weather, store, predictions, runs)

    with pytest.raises(OriginOutOfRangeError):
        service.forecast()


# ---------------------------------------------------------------- weather sent by the operator (step 6.0c)


def test_provided_weather_is_used_instead_of_open_meteo(service, weather, weather_forecast_24h, predictions):
    # The operator fetched it from another IP when Open-Meteo refused Render's: Open-Meteo is not called
    forecast = service.forecast(weather=weather_forecast_24h)

    assert weather.origins == []
    assert forecast.weather_source == "provided"
    assert predictions.saved[0].weather_source == "provided"
    assert predictions.summaries[0].weather_source == "provided"


def test_provided_weather_gives_the_same_forecast_as_open_meteo_with_it(service, weather_forecast_24h):
    from_open_meteo = service.forecast(explain=False)
    provided = service.forecast(explain=False, weather=weather_forecast_24h)

    assert provided.predictions == from_open_meteo.predictions


def test_provided_weather_that_misses_the_origin_is_an_error(service, weather, weather_forecast_24h, predictions,
                                                              runs):
    late = weather_forecast_24h.assign(time_utc=weather_forecast_24h["time_utc"] + timedelta(hours=3))

    with pytest.raises(ValidationError, match="does not cover"):
        service.forecast(weather=late)

    assert weather.origins == []  # no silent fallback to Open-Meteo: the operator sent it for a reason
    assert predictions.saved == []
    assert runs.get("run-1")["status"] == "error"


# ---------------------------------------------------------------- AI explanation


def test_forecast_with_mock_explanation(service):
    # Without an AI client the service uses the mock (AI_PROVIDER=mock by default)
    forecast = service.forecast()

    assert forecast.explanation
    assert (forecast.provider, forecast.ai_model) == ("mock", None)
    assert "±640 MW" in forecast.explanation  # MAE read from the saved metrics


def test_forecast_with_the_real_provider(observations, weather, store, predictions, runs):
    ai_client = FakeAIClient("The peak is at 20:00.")
    service = ForecastService(observations, weather, store, predictions, runs, ai_client=ai_client)

    forecast = service.forecast()

    assert forecast.explanation == "The peak is at 20:00."
    assert (forecast.provider, forecast.ai_model) == ("nvidia", "fake/model")


def test_the_ai_client_receives_the_summary_of_this_forecast(observations, weather, store, predictions, runs):
    ai_client = FakeAIClient()
    service = ForecastService(observations, weather, store, predictions, runs, ai_client=ai_client)

    forecast = service.forecast()

    summary = ai_client.summaries[0]
    predicted = [p.predicted_mw for p in forecast.predictions]
    assert summary.peak_mw == round(max(predicted))
    assert summary.mean_temperature_c == pytest.approx(FORECAST_TEMPERATURE_C)
    assert summary.model_mae_mw == 640
    assert summary.change_vs_last_week_pct is not None  # the history covers the previous week


def test_forecast_falls_back_to_mock_when_ai_fails(observations, weather, store, predictions, runs, caplog):
    service = ForecastService(observations, weather, store, predictions, runs, ai_client=FailingAIClient())

    forecast = service.forecast()

    assert forecast.explanation  # the mock text
    assert (forecast.provider, forecast.ai_model) == (FALLBACK_PROVIDER, None)
    assert runs.get("run-1")["status"] == "ok"  # the AI provider is not in the critical path
    assert "using the mock explanation" in caplog.text


def test_forecast_without_explanation(observations, weather, store, predictions, runs):
    ai_client = FakeAIClient()
    service = ForecastService(observations, weather, store, predictions, runs, ai_client=ai_client)

    forecast = service.forecast(explain=False)

    assert (forecast.explanation, forecast.provider, forecast.ai_model) == (None, None, None)
    assert ai_client.summaries == []  # no call to the AI provider


def test_explanation_without_saved_metrics_omits_the_model_error(observations, weather, predictions, runs,
                                                                 small_trained_model):
    store = FakeModelStore(StoredModel(model=small_trained_model, version=MODEL_VERSION, metrics={}))
    ai_client = FakeAIClient()

    ForecastService(observations, weather, store, predictions, runs, ai_client=ai_client).forecast()

    assert ai_client.summaries[0].model_mae_mw is None


def test_predictions_are_saved_even_if_the_explanation_fails(observations, weather, store, predictions, runs):
    ForecastService(observations, weather, store, predictions, runs, ai_client=FailingAIClient()).forecast()

    assert len(predictions.saved) == 1


def test_the_stored_forecast_includes_the_explanation(service, predictions):
    forecast = service.forecast()

    assert predictions.latest() == forecast
    assert predictions.latest().explanation


def test_the_stored_forecast_records_the_fallback_provider(observations, weather, store, predictions, runs):
    forecast = ForecastService(
        observations, weather, store, predictions, runs, ai_client=FailingAIClient()
    ).forecast()

    assert predictions.latest().provider == FALLBACK_PROVIDER == forecast.provider


def test_a_forecast_without_explanation_is_stored_without_one(service, predictions):
    service.forecast(explain=False)

    assert predictions.latest().explanation is None


class _BrokenAIClient:
    """Fails with something that is not an `ExternalServiceError`: a bug, not a provider outage."""
    name = "nvidia"
    model = "fake/model"

    def explain(self, summary):
        raise RuntimeError("bug while explaining")


def test_an_unexpected_error_while_explaining_saves_nothing(observations, weather, store, predictions, runs):
    service = ForecastService(observations, weather, store, predictions, runs, ai_client=_BrokenAIClient())

    with pytest.raises(RuntimeError, match="bug while explaining"):
        service.forecast()

    assert predictions.saved == []  # all or nothing: never a run without its explanation
    assert [run["status"] for run in runs.runs.values()] == ["error"]


# --- explain: a new explanation for a stored forecast (`POST /explain`)


class _TimingOutAIClient:
    name = "nvidia"
    model = "fake/model"

    def explain(self, summary):
        raise ExternalTimeoutError("NVIDIA API did not answer in 30 s")


def _service_with(observations, weather, store, predictions, runs, ai_client) -> ForecastService:
    return ForecastService(observations, weather, store, predictions, runs, ai_client=ai_client)


def test_every_forecast_stores_its_summary_even_without_explanation(service, predictions):
    forecast = service.forecast(explain=False)

    summary = predictions.latest_run().summary
    assert summary is not None
    assert summary.peak_mw == round(max(p.predicted_mw for p in forecast.predictions))
    assert summary.model_mae_mw == 640  # the MAE of the model that made it, from SAVED_METRICS


def test_the_stored_summary_is_the_one_the_explanation_was_written_from(observations, weather, store, predictions,
                                                                       runs):
    ai_client = FakeAIClient()

    _service_with(observations, weather, store, predictions, runs, ai_client).forecast()

    assert predictions.latest_run().summary == ai_client.summaries[0]


def test_explain_the_latest_forecast_stores_the_new_text(observations, weather, store, predictions, runs):
    _service_with(observations, weather, store, predictions, runs, None).forecast(explain=False)
    ai_client = FakeAIClient("Fresh explanation.")

    explained = _service_with(observations, weather, store, predictions, runs, ai_client).explain()

    assert (explained.explanation, explained.provider, explained.ai_model) == ("Fresh explanation.", "nvidia",
                                                                              "fake/model")
    assert predictions.latest() == explained


def test_explain_reuses_the_stored_summary_without_any_external_call(observations, weather, store, predictions,
                                                                    runs):
    _service_with(observations, weather, store, predictions, runs, None).forecast(explain=False)
    stored_summary = predictions.latest_run().summary
    failing_weather = FakeWeatherForecastClient(error=ExternalServiceError("Open-Meteo answered 500"))
    ai_client = FakeAIClient()

    # Open-Meteo down and no model: neither is needed to explain a stored forecast
    _service_with(observations, failing_weather, FakeModelStore(), predictions, runs, ai_client).explain()

    assert ai_client.summaries == [stored_summary]
    assert failing_weather.origins == []


def test_explain_a_given_origin(observations, weather, store, predictions, runs):
    service = _service_with(observations, weather, store, predictions, runs, FakeAIClient("Text."))
    earlier = FORECAST_ORIGIN - timedelta(hours=24)
    service.forecast(origin=earlier, explain=False)
    service.forecast(explain=False)  # a newer forecast that must not be the one explained

    explained = service.explain(earlier)

    assert explained.origin == earlier
    assert predictions.saved[0].explanation == "Text."
    assert predictions.saved[1].explanation is None


def test_explain_a_forecast_stored_without_a_summary_raises(service, predictions):
    forecast = service.forecast(explain=False)
    predictions.save(forecast)  # like a run saved before summaries were stored: no summary

    with pytest.raises(SummaryNotStoredError, match="POST /forecast"):
        service.explain()


def test_explain_without_a_stored_forecast_raises(service):
    with pytest.raises(ForecastNotFoundError, match="POST /forecast"):
        service.explain()


def test_explain_an_origin_without_a_forecast_raises(service):
    service.forecast(explain=False)

    with pytest.raises(ForecastNotFoundError, match="origin"):
        service.explain(FORECAST_ORIGIN - timedelta(hours=5))


@pytest.mark.parametrize(
    ("ai_client", "error"),
    [(FailingAIClient(), ExternalServiceError), (_TimingOutAIClient(), ExternalTimeoutError)],
)
def test_explain_never_falls_back_to_the_mock(observations, weather, store, predictions, runs, ai_client, error):
    _service_with(observations, weather, store, predictions, runs, FakeAIClient("Old text.")).forecast()

    with pytest.raises(error):
        _service_with(observations, weather, store, predictions, runs, ai_client).explain()

    assert predictions.latest().explanation == "Old text."  # the stored explanation is kept


def test_a_forecast_without_explanation_is_saved_even_if_its_summary_cannot_be_built(
    observations, weather_forecast_24h, store, predictions, runs
):
    no_temperature = FakeWeatherForecastClient(weather_forecast_24h.assign(temperature_2m=float("nan")))
    service = ForecastService(observations, no_temperature, store, predictions, runs)

    forecast = service.forecast(explain=False)

    saved = predictions.latest_run()
    assert saved.forecast == forecast
    assert saved.summary is None  # `/explain` will answer 409 for it


def test_with_explanation_a_summary_that_cannot_be_built_fails_the_forecast(
    observations, weather_forecast_24h, store, predictions, runs
):
    no_temperature = FakeWeatherForecastClient(weather_forecast_24h.assign(temperature_2m=float("nan")))
    service = ForecastService(observations, no_temperature, store, predictions, runs)

    with pytest.raises(ValueError, match="temperature"):
        service.forecast()

    assert predictions.saved == []
