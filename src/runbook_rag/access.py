"""Access control for /ask, the only endpoint that spends LLM money: an API key check and a call limit."""
from __future__ import annotations

import hmac
import math
import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_S = 60.0


def key_matches(given: str | None, expected: str) -> bool:
    """Constant-time comparison, so response times do not reveal how much of a guess was right."""
    return hmac.compare_digest((given or "").encode(), expected.encode())


class RateLimiter:
    """At most `per_minute` calls in any 60 s window, over all callers together. 0 = no limit.

    The limit is global on purpose: it caps spend, and a per-IP limit would trust a forwarded header that
    callers can forge. State is in memory, so each process or replica counts on its own.
    """

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        if per_minute < 0:
            raise ValueError("per_minute must be 0 (no limit) or more")
        self.per_minute = per_minute
        self._clock = clock
        self._accepted: deque[float] = deque()
        self._lock = threading.Lock()

    def try_acquire(self) -> int | None:
        """None if the call may go ahead, else the whole seconds to wait. Refused calls are not counted."""
        if self.per_minute == 0:
            return None
        with self._lock:
            now = self._clock()
            while self._accepted and now - self._accepted[0] >= WINDOW_S:
                self._accepted.popleft()
            if len(self._accepted) < self.per_minute:
                self._accepted.append(now)
                return None
            return max(1, math.ceil(WINDOW_S - (now - self._accepted[0])))
