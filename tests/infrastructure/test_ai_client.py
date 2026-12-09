"""Tests of the AI edge. No network, except `test_nvidia_real_request` (marked `integration`)."""

import json
import os
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from dotenv import dotenv_values

from energy_forecast.config import PROJECT_DIR, Settings
from huggingface_hub.errors import InferenceTimeoutError
from pydantic import ValidationError as PydanticValidationError

from energy_forecast.domain.errors import ExternalServiceError, ExternalTimeoutError
from energy_forecast.domain.models import ForecastSummary
from energy_forecast.infrastructure.ai_client import (
    MAX_TOKENS,
    SYSTEM_PROMPT,
    AIClient,
    MockClient,
    NvidiaClient,
    get_client,
)

MADRID = ZoneInfo("Europe/Madrid")


def make_summary(**changes) -> ForecastSummary:
    values = {
        "period_start_local": datetime(2025, 1, 8, 1, 0, tzinfo=MADRID),
        "period_end_local": datetime(2025, 1, 9, 0, 0, tzinfo=MADRID),
        "peak_time_local": datetime(2025, 1, 8, 20, 0, tzinfo=MADRID),
        "peak_mw": 34_512,
        "valley_time_local": datetime(2025, 1, 8, 4, 0, tzinfo=MADRID),
        "valley_mw": 22_105,
        "mean_mw": 28_730,
        "change_vs_last_week_pct": 3.4,
        "mean_temperature_c": 8.6,
        "is_holiday": False,
        "is_weekend": False,
        "model_mae_mw": 640,
    }
    return ForecastSummary(**{**values, **changes})


# ---------------------------------------------------------------- MockClient


def test_mock_client_is_deterministic():
    summary = make_summary()

    assert MockClient().explain(summary) == MockClient().explain(summary)


def test_mock_explanation_contains_the_summary_figures():
    text = MockClient().explain(make_summary())

    assert "34,512 MW" in text and "on Jan 08 at 20:00" in text  # peak
    assert "22,105 MW" in text and "on Jan 08 at 04:00" in text  # valley
    assert "28,730 MW" in text  # mean
    assert "3.4% higher" in text
    assert "8.6 °C" in text
    assert "±640 MW" in text


def test_mock_explanation_says_when_the_weather_is_last_weeks():
    # Step 6.0b: Open-Meteo was unavailable, so the reader must know the weather is not a forecast
    assert "observed weather of a week earlier" in MockClient().explain(make_summary(weather_source="fallback"))
    assert "week earlier" not in MockClient().explain(make_summary(change_vs_last_week_pct=None))


def test_the_prompt_explains_every_weather_source():
    # Step 6.0c: "provided" is Open-Meteo's forecast fetched elsewhere, not something to warn about
    for source in ("fallback", "open-meteo", "provided"):
        assert source in SYSTEM_PROMPT


def test_mock_explanation_with_lower_demand_than_last_week():
    assert "2.5% lower" in MockClient().explain(make_summary(change_vs_last_week_pct=-2.5))


def test_mock_explanation_without_last_week_data():
    text = MockClient().explain(make_summary(change_vs_last_week_pct=None))

    assert "There is no data from the previous week" in text
    assert "None" not in text


def test_mock_explanation_with_no_change():
    assert "the same demand" in MockClient().explain(make_summary(change_vs_last_week_pct=0.0))


@pytest.mark.parametrize(
    ("is_holiday", "is_weekend", "expected"),
    [
        (True, False, "includes a national holiday,"),
        (False, True, "includes a weekend,"),
        (True, True, "includes a national holiday and a weekend,"),
    ],
)
def test_mock_explanation_mentions_holiday_and_weekend(is_holiday, is_weekend, expected):
    text = MockClient().explain(make_summary(is_holiday=is_holiday, is_weekend=is_weekend))

    assert expected in text


def test_mock_explanation_on_an_ordinary_day_does_not_mention_the_calendar():
    text = MockClient().explain(make_summary())

    assert "holiday" not in text and "weekend" not in text


def test_mock_client_identifies_itself():
    client = MockClient()

    assert client.name == "mock"
    assert client.model is None


# AI_MOCK_MODE (course E2E II B2): provoke the provider failures without network or keys


def test_mock_mode_ok_explains():
    assert MockClient(mode="ok").explain(make_summary()) == MockClient().explain(make_summary())


def test_mock_mode_down_raises_an_upstream_error_that_is_not_a_timeout():
    with pytest.raises(ExternalServiceError, match="AI_MOCK_MODE=down") as raised:
        MockClient(mode="down").explain(make_summary())

    assert not isinstance(raised.value, ExternalTimeoutError)


def test_mock_mode_timeout_raises_a_timeout_at_once():
    with pytest.raises(ExternalTimeoutError, match="AI_MOCK_MODE=timeout"):
        MockClient(mode="timeout").explain(make_summary())


def test_unknown_mock_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        MockClient(mode="slow")


# ---------------------------------------------------------------- get_client


def test_get_client_defaults_to_mock(mock_settings):
    client: AIClient = get_client(mock_settings)

    assert isinstance(client, MockClient)
    assert client.name == "mock"


@pytest.mark.parametrize("mode", ["down", "timeout"])
def test_get_client_passes_the_mock_mode(mode):
    client = get_client(Settings(_env_file=None, ai_mock_mode=mode))

    with pytest.raises(ExternalServiceError, match=f"AI_MOCK_MODE={mode}"):
        client.explain(make_summary())


def test_mock_mode_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("AI_MOCK_MODE", "timeout")

    assert Settings(_env_file=None).ai_mock_mode == "timeout"


def test_invalid_mock_mode_fails_the_settings():
    with pytest.raises(PydanticValidationError, match="ai_mock_mode"):
        Settings(_env_file=None, ai_mock_mode="slow")


def test_get_client_unsupported_provider_raises(mock_settings):
    # `Settings` only accepts known providers, so an unsupported one is simulated with `model_copy`
    settings = mock_settings.model_copy(update={"ai_provider": "other"})

    with pytest.raises(ValueError, match="Unsupported AI provider 'other'"):
        get_client(settings)


def test_get_client_nvidia():
    settings = Settings(_env_file=None, ai_provider="nvidia", nvidia_api_key="nvapi-test", nvidia_model="owner/model")

    client = get_client(settings)

    assert isinstance(client, NvidiaClient)
    assert (client.name, client.model) == ("nvidia", "owner/model")


# ---------------------------------------------------------------- NvidiaClient (fake InferenceClient)


class FakeInferenceClient:
    """Records the `chat_completion` calls and returns `answer`, or raises `error`."""

    def __init__(self, content: str | None = "The demand peaks at 20:00.", finish_reason: str = "stop",
                 error: Exception | None = None, choices: bool = True) -> None:
        self._content, self._finish_reason, self._error, self._choices = content, finish_reason, error, choices
        self.calls: list[dict] = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        message = SimpleNamespace(content=self._content)
        choices = [SimpleNamespace(message=message, finish_reason=self._finish_reason)] if self._choices else []
        return SimpleNamespace(choices=choices)


def nvidia_client(**fake_options) -> tuple[NvidiaClient, FakeInferenceClient]:
    fake = FakeInferenceClient(**fake_options)
    return NvidiaClient("nvapi-test", "owner/model", inference_client=fake), fake


def test_nvidia_client_returns_the_answer():
    client, _ = nvidia_client(content="  The demand peaks at 20:00.  ")

    assert client.explain(make_summary()) == "The demand peaks at 20:00."


def test_nvidia_request_sends_prompt_summary_and_disables_reasoning():
    client, fake = nvidia_client()
    summary = make_summary()

    client.explain(summary)

    call = fake.calls[0]
    assert call["model"] == "owner/model"
    assert call["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert json.loads(call["messages"][1]["content"]) == summary.model_dump(mode="json")
    assert call["max_tokens"] == MAX_TOKENS
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_nvidia_reasoning_block_is_removed():
    client, _ = nvidia_client(content="<think>let me compute...</think>The peak is at 20:00.")

    assert client.explain(make_summary()) == "The peak is at 20:00."


@pytest.mark.parametrize(
    ("fake_options", "message"),
    [
        ({"error": RuntimeError("429 Too Many Requests")}, "429"),
        ({"content": None}, "empty explanation"),
        ({"content": "   "}, "empty explanation"),
        ({"content": "The system peaked", "finish_reason": "length"}, "cut off"),
        ({"choices": False}, "no choices"),
    ],
    ids=["http-error", "none", "blank", "cut-off", "no-choices"],  # timeouts: their own test (504)
)
def test_nvidia_failures_raise_external_service_error(fake_options, message):
    client, _ = nvidia_client(**fake_options)

    with pytest.raises(ExternalServiceError, match=message):
        client.explain(make_summary())


# ---------------------------------------------------------------- real API


def _real_api_key() -> str | None:
    return os.environ.get("NVIDIA_API_KEY") or dotenv_values(PROJECT_DIR / ".env").get("NVIDIA_API_KEY") or None


@pytest.mark.integration
@pytest.mark.skipif(_real_api_key() is None, reason="NVIDIA_API_KEY not configured")
def test_nvidia_real_request():
    client = NvidiaClient(_real_api_key(), Settings(_env_file=None).nvidia_model)

    text = client.explain(make_summary())

    assert len(text) > 20
    assert "<think>" not in text


def test_mock_explanation_without_model_error():
    text = MockClient().explain(make_summary(model_mae_mw=None))

    assert "model error" not in text and "None" not in text


@pytest.mark.parametrize(
    "error",
    [InferenceTimeoutError("Inference call timed out: https://integrate.api.nvidia.com/v1/chat/completions"),
     TimeoutError("timed out")],
    ids=["huggingface-hub", "builtin"],
)
def test_nvidia_timeout_raises_external_timeout_error(error):
    client, _ = nvidia_client(error=error)

    with pytest.raises(ExternalTimeoutError, match="did not answer within 20 s"):
        client.explain(make_summary())


def test_nvidia_timeout_found_in_the_exception_chain():
    try:
        raise TimeoutError("read timed out")
    except TimeoutError as cause:
        wrapper = RuntimeError("request failed")
        wrapper.__cause__ = cause
    client, _ = nvidia_client(error=wrapper)

    with pytest.raises(ExternalTimeoutError):
        client.explain(make_summary())


def test_nvidia_http_error_is_not_a_timeout():
    client, _ = nvidia_client(error=RuntimeError("429 Too Many Requests"))

    with pytest.raises(ExternalServiceError) as raised:
        client.explain(make_summary())

    assert not isinstance(raised.value, ExternalTimeoutError)


def test_nvidia_http_error_includes_the_status_code():
    class HTTPError(Exception):
        response = SimpleNamespace(status_code=401)

    client, _ = nvidia_client(error=HTTPError("Request ID: abc"))

    with pytest.raises(ExternalServiceError, match="HTTP 401"):
        client.explain(make_summary())


class _MalformedInferenceClient:
    """An answer whose choice has no message: the provider's fault, so it must fall back like any other."""

    def chat_completion(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=None, finish_reason="stop")])


def test_nvidia_malformed_answer_raises_external_service_error():
    client = NvidiaClient("nvapi-test", "owner/model", inference_client=_MalformedInferenceClient())

    with pytest.raises(ExternalServiceError, match="unexpected answer"):
        client.explain(make_summary())


def test_max_tokens_leaves_room_for_four_sentences():
    """200 cut off real answers twice on 2026-12-09 (step 6.4)."""
    assert MAX_TOKENS >= 400


class _NoFinishReasonInferenceClient:
    def chat_completion(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="The peak is at 20:00."))])


def test_nvidia_answer_without_finish_reason_raises_external_service_error():
    client = NvidiaClient("nvapi-test", "owner/model", inference_client=_NoFinishReasonInferenceClient())

    with pytest.raises(ExternalServiceError, match="unexpected answer"):
        client.explain(make_summary())
