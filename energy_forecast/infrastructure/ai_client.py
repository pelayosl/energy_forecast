"""AI edge: natural-language explanation of the forecast (mock by default; NVIDIA API Catalog optional, D13).

The explanation is written in English. The figures come already computed
in the `ForecastSummary`: the clients only write them up.
"""

import re
from datetime import datetime
from typing import Protocol, get_args

from huggingface_hub import InferenceClient

from energy_forecast.config import AIMockMode, Settings
from energy_forecast.domain.errors import ExternalServiceError, ExternalTimeoutError
from energy_forecast.domain.models import ForecastSummary

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Reasoning that some models write inside the answer; removed just in case reasoning gets enabled
_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

# Used by the real client
SYSTEM_PROMPT = (
    "You are a power-system analyst. Explain the demand forecast in English, in 3-4 sentences. "
    "Use only the data provided and do not invent figures. "
    "If weather_source is \"fallback\", the weather forecast was unavailable: say that the forecast uses the "
    "observed weather of a week earlier, so it is less reliable. \"open-meteo\" and \"provided\" are both a real "
    "weather forecast: do not mention the weather source then."
)
# 3-4 sentences take about 120-180 tokens: 200 cut real answers off (step 6.4); only generated tokens are paid
MAX_TOKENS = 400
TEMPERATURE = 0.3
REQUEST_TIMEOUT_S = 20


class AIClient(Protocol):
    """Minimal interface of the AI edge."""
    name: str
    model: str | None

    def explain(self, summary: ForecastSummary) -> str:
        """Returns a short explanation of the forecast from its numeric summary."""


def _mw(value: float) -> str:
    """30000 → '30,000 MW'."""
    return f"{value:,.0f} MW"


def _when(moment: datetime) -> str:
    """Local datetime → 'on Jan 08 at 20:00'."""
    return f"{moment:%b %d} at {moment:%H:%M}"


def _number(value: float, decimals: int = 1) -> str:
    """12.5 → '12.5'."""
    return f"{value:.{decimals}f}"


class MockClient:
    """Deterministic client without network: fills an English template with the summary. Default in tests and CI.

    `mode` (`AI_MOCK_MODE`) provokes the failures of a real provider without network or keys (course E2E II B2):
    `down` raises `ExternalServiceError` (502 in `/explain`), `timeout` raises `ExternalTimeoutError` at once (504),
    without waiting. `/forecast` falls back to a healthy mock either way.
    """
    name = "mock"
    model = None

    def __init__(self, mode: AIMockMode = "ok") -> None:
        if mode not in get_args(AIMockMode):
            raise ValueError(f"Unknown mock mode '{mode}': use one of {get_args(AIMockMode)}")
        self._mode = mode

    def explain(self, summary: ForecastSummary) -> str:
        """The same summary always produces the same text; every figure comes from the summary."""
        if self._mode == "down":
            raise ExternalServiceError("Mock AI provider is down (AI_MOCK_MODE=down)")
        if self._mode == "timeout":
            raise ExternalTimeoutError("Mock AI provider did not answer in time (AI_MOCK_MODE=timeout)")
        sentences = [
            f"From {_when(summary.period_start_local)} to {_when(summary.period_end_local)}, the average demand "
            f"is forecast at {_mw(summary.mean_mw)}.",
            f"The peak will be on {_when(summary.peak_time_local)} ({_mw(summary.peak_mw)}) and the valley "
            f"on {_when(summary.valley_time_local)} ({_mw(summary.valley_mw)}).",
        ]

        if summary.change_vs_last_week_pct is None:
            sentences.append("There is no data from the previous week to compare against.")
        elif summary.change_vs_last_week_pct == 0:
            sentences.append("This is the same demand as in the same hours of the previous week.")
        else:
            direction = "higher" if summary.change_vs_last_week_pct > 0 else "lower"
            sentences.append(f"This is {_number(abs(summary.change_vs_last_week_pct))}% {direction} than in the "
                             f"same hours of the previous week.")
        if summary.weather_source == "fallback":
            sentences.append(f"The weather forecast was unavailable, so the forecast uses the observed weather of a "
                             f"week earlier (mean {_number(summary.mean_temperature_c)} °C) and is less reliable.")
        else:
            sentences.append(f"The forecast mean temperature is {_number(summary.mean_temperature_c)} °C.")

        context = [label for flag, label in ((summary.is_holiday, "a national holiday"),
                                             (summary.is_weekend, "a weekend")) if flag]
        if context:
            sentences.append(f"The period includes {' and '.join(context)}, which usually lowers demand.")

        if summary.model_mae_mw is not None:
            sentences.append(f"Mean model error on the test set: ±{_mw(summary.model_mae_mw)}.")
        return " ".join(sentences)


class NvidiaClient:
    """NVIDIA API Catalog client (D13): `chat_completion` through `huggingface_hub.InferenceClient`.

    The endpoint is OpenAI-compatible, so the course's `InferenceClient` works with `base_url`.
    Nemotron is a reasoning model: reasoning is disabled (`enable_thinking=False`). With it enabled, a manual
    test spent 196 of the 200 tokens reasoning and returned a cut-off answer.
    Any provider failure (network, 4xx/5xx, empty or cut-off answer) raises `ExternalServiceError`, and a timeout
    its subclass `ExternalTimeoutError`, so the forecast service can fall back to the mock.
    """
    name = "nvidia"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = REQUEST_TIMEOUT_S,
        inference_client: InferenceClient | None = None,
    ) -> None:
        self.model = model
        self._timeout_s = timeout_s
        # Injectable so tests can replace the HTTP client with a fake
        self._client = inference_client or InferenceClient(base_url=NVIDIA_BASE_URL, api_key=api_key, timeout=timeout_s)

    def explain(self, summary: ForecastSummary) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": summary.model_dump_json()},
        ]
        try:
            output = self._client.chat_completion(
                messages=messages,
                model=self.model,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as exc:  # network errors, timeouts and HTTP errors of `huggingface_hub`
            if _is_timeout(exc):
                raise ExternalTimeoutError(
                    f"NVIDIA API did not answer within {self._timeout_s:g} s ({type(exc).__name__}): {exc}"
                ) from exc
            # HTTP errors carry the response: its status (401 invalid key, 429 rate limit…) says more than the text
            status = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {status}, " if status else ""
            raise ExternalServiceError(f"NVIDIA API request failed ({detail}{type(exc).__name__}): {exc}") from exc

        try:
            choices = output.choices
            if not choices:
                raise ExternalServiceError("NVIDIA API returned no choices")
            choice = choices[0]
            text = _THINK_BLOCK.sub("", choice.message.content or "").strip()
            finish_reason = choice.finish_reason
        except (AttributeError, TypeError) as exc:  # a malformed answer is the provider's failure too
            raise ExternalServiceError(f"NVIDIA API returned an unexpected answer ({type(exc).__name__}): {exc}") from exc
        if not text:
            raise ExternalServiceError("NVIDIA API returned an empty explanation")
        if finish_reason == "length":
            raise ExternalServiceError(f"NVIDIA API explanation was cut off at {MAX_TOKENS} tokens")
        return text


def _is_timeout(exc: BaseException) -> bool:
    """`huggingface_hub` raises `InferenceTimeoutError`, a builtin `TimeoutError`; it is also searched in the
    exception's causes in case a library wraps it."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, TimeoutError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def get_client(settings: Settings) -> AIClient:
    """Returns the client for `AI_PROVIDER`: `mock` (by default, with `AI_MOCK_MODE`) or `nvidia` (D13)."""
    if settings.ai_provider == "mock":
        return MockClient(settings.ai_mock_mode)
    if settings.ai_provider == "nvidia":
        return NvidiaClient(settings.nvidia_api_key.get_secret_value(), settings.nvidia_model)
    raise ValueError(f"Unsupported AI provider '{settings.ai_provider}': use 'mock' or 'nvidia'")
