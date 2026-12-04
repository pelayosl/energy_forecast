"""`AIStatusRecorder` and `RecordingAIClient`: the last AI call outcome that `/health` reports."""

from datetime import datetime, timezone

import pytest

from energy_forecast.domain.errors import ExternalServiceError
from energy_forecast.infrastructure.ai_client import MockClient
from energy_forecast.infrastructure.ai_status import AIStatusRecorder, RecordingAIClient
from tests.fakes import FailingAIClient
from tests.infrastructure.test_ai_client import make_summary

NOW = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def recorder() -> AIStatusRecorder:
    return AIStatusRecorder(clock=lambda: NOW)


@pytest.fixture
def forecast_summary():
    return make_summary()


def test_nothing_recorded_before_the_first_call(recorder):
    assert recorder.last is None


def test_a_successful_call_is_recorded(recorder, forecast_summary):
    client = RecordingAIClient(MockClient(), recorder)

    text = client.explain(forecast_summary)

    assert text == MockClient().explain(forecast_summary)
    assert (recorder.last.ok, recorder.last.at, recorder.last.error_type) == (True, NOW, None)


def test_a_failed_call_is_recorded_and_raised(recorder, forecast_summary):
    client = RecordingAIClient(FailingAIClient(), recorder)

    with pytest.raises(ExternalServiceError):
        client.explain(forecast_summary)

    assert (recorder.last.ok, recorder.last.error_type) == (False, "ExternalServiceError")


def test_only_the_last_call_counts(recorder, forecast_summary):
    with pytest.raises(ExternalServiceError):
        RecordingAIClient(FailingAIClient(), recorder).explain(forecast_summary)

    RecordingAIClient(MockClient(), recorder).explain(forecast_summary)

    assert recorder.last.ok


def test_the_wrapper_keeps_the_provider_name_and_model(recorder):
    client = RecordingAIClient(FailingAIClient(), recorder)

    assert (client.name, client.model) == ("nvidia", "fake/model")
