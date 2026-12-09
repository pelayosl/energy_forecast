"""Rate limit of the paid endpoints (step 6.4): `POST /forecast` and `POST /explain` need no token, and each call
can spend an Open-Meteo request and a paid AI call, so they share one budget per API process.

Not per client: behind Render's proxy every caller looks alike, and the point is to cap what the API spends, not to
be fair between callers. A process restart resets it; with several processes each has its own budget.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable

PAID_CALLS_PER_MINUTE = 6
WINDOW_S = 60


class RateLimiter:
    """Sliding window: at most `max_calls` accepted calls in any `window_s` seconds. Thread-safe (sync routes run
    in a thread pool). Refused calls do not count, so a client that keeps retrying is let in once the window frees."""

    def __init__(self, max_calls: int, window_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_calls = max_calls
        self.window_s = window_s
        self._clock = clock
        self._accepted: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float | None:
        """`None` if the call may go ahead (and it is counted); otherwise the seconds until it may."""
        with self._lock:
            now = self._clock()
            while self._accepted and now - self._accepted[0] >= self.window_s:
                self._accepted.popleft()
            if len(self._accepted) < self.max_calls:
                self._accepted.append(now)
                return None
            return self._accepted[0] + self.window_s - now


def retry_after_header(seconds: float) -> str:
    """Whole seconds, rounded up and at least 1, as `Retry-After` requires."""
    return str(max(1, math.ceil(seconds)))
