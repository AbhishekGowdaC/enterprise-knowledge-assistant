"""
In-memory throttle for repeated failed logins.

State lives in this process only. That is enough for a single-server
deployment; with several workers, back it with Redis instead. Behind a
reverse proxy, make sure the real client IP reaches the app (for example
uvicorn's --proxy-headers) or every user will share one bucket.
"""

import threading
import time
from collections import deque


class FailureThrottle:
    def __init__(self, max_failures, window_seconds, clock=time.monotonic):
        self.max_failures = max_failures
        self.window = window_seconds
        self._clock = clock
        self._failures: dict[str, deque] = {}
        self._lock = threading.Lock()

    def _prune(self, key, now):
        recent = self._failures.get(key)

        if recent is None:
            return None

        while recent and now - recent[0] >= self.window:
            recent.popleft()

        if not recent:
            del self._failures[key]
            return None

        return recent

    def retry_after(self, key) -> int:
        """Seconds until another attempt is allowed, or 0 if allowed now."""
        with self._lock:
            now = self._clock()
            recent = self._prune(key, now)

            if recent is None or len(recent) < self.max_failures:
                return 0

            return max(1, int(self.window - (now - recent[0])) + 1)

    def record_failure(self, key) -> None:
        with self._lock:
            now = self._clock()

            # Keep memory bounded if someone sprays many different keys.
            if len(self._failures) > 10_000:
                for stale_key in list(self._failures):
                    self._prune(stale_key, now)

            self._failures.setdefault(key, deque()).append(now)

    def reset(self, key) -> None:
        with self._lock:
            self._failures.pop(key, None)
