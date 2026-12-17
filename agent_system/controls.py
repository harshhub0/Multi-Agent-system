"""Runtime controls for API usage."""

import os
import threading
import time
from collections import defaultdict, deque


class PerUserRateLimiter:
    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = max(0, limit)
        self.window_seconds = max(0.001, window_seconds)
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, user_id: str) -> bool:
        if self.limit == 0:
            return True
        now = time.monotonic()
        with self._lock:
            events = self._events[user_id]
            cutoff = now - self.window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            return True


class PerUserTokenBudget:
    def __init__(self, limit: int) -> None:
        self.limit = max(0, limit)
        self._used: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def remaining(self, user_id: str) -> int:
        if self.limit == 0:
            return 0
        with self._lock:
            return max(0, self.limit - self._used[user_id])

    def record(self, user_id: str, tokens: int) -> int:
        if self.limit == 0:
            return 0
        with self._lock:
            self._used[user_id] += max(0, tokens)
            return self._used[user_id]

    def exceeded(self, user_id: str) -> bool:
        return self.limit > 0 and self.remaining(user_id) == 0


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default
