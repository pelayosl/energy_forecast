"""Last known outcome of an AI call in this process, for the `ai_provider` check of `/health` (no live call).

The API creates one `AIStatusRecorder` and wraps its AI client with `RecordingAIClient`, so `/forecast` and
`/explain` calls both update it. It lives in memory: after a restart there is no outcome until the next call.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from energy_forecast.domain.models import ForecastSummary
from energy_forecast.infrastructure.ai_client import AIClient


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class AICallOutcome:
    at: datetime
    ok: bool
    error_type: str | None = None  # exception class name of a failed call; never its message


class AIStatus(Protocol):
    """What `/health` reads: the last AI call outcome, `None` before the first call."""

    @property
    def last(self) -> AICallOutcome | None: ...


class AIStatusRecorder:
    """Keeps only the last outcome; thread-safe (sync routes run in a thread pool)."""

    def __init__(self, clock: Callable[[], datetime] = _now_utc) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._last: AICallOutcome | None = None

    def record(self, ok: bool, error_type: str | None = None) -> None:
        with self._lock:
            self._last = AICallOutcome(at=self._clock(), ok=ok, error_type=None if ok else error_type)

    @property
    def last(self) -> AICallOutcome | None:
        with self._lock:
            return self._last


class RecordingAIClient:
    """`AIClient` that delegates to another one and records the outcome of each call (exceptions are re-raised)."""

    def __init__(self, inner: AIClient, recorder: AIStatusRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def model(self) -> str | None:
        return self._inner.model

    def explain(self, summary: ForecastSummary) -> str:
        try:
            text = self._inner.explain(summary)
        except Exception as exc:
            self._recorder.record(ok=False, error_type=type(exc).__name__)
            raise
        self._recorder.record(ok=True)
        return text
