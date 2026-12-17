"""Response caching with Redis and a process-local fallback."""

import hashlib
import json
import os
import threading
from typing import Any


class ResponseCache:
    def __init__(self) -> None:
        self._memory: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._ttl = int(os.getenv("ASTAPI_CACHE_TTL_SECONDS", "300"))
        self._redis = None
        if os.getenv("ASTAPI_REDIS_ENABLED", "true").lower() not in {"0", "false", "no"}:
            try:
                import redis

                client = redis.Redis.from_url(
                    os.getenv("ASTAPI_REDIS_URL", "redis://localhost:6379/0"),
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                    decode_responses=True,
                )
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @staticmethod
    def key(thread_id: str, message: str, allowed_tools: list[str]) -> str:
        payload = json.dumps(
            [thread_id, message, sorted(allowed_tools)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"astapi:chat:{digest}"

    def get(self, key: str) -> str | None:
        if self._redis is not None:
            try:
                value = self._redis.get(key)
                if value is not None:
                    return value
            except Exception:
                pass
        import time

        with self._lock:
            item = self._memory.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= time.monotonic():
                self._memory.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        serialized = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                self._redis.setex(key, max(1, self._ttl), serialized)
                return
            except Exception:
                pass
        import time

        with self._lock:
            self._memory[key] = (time.monotonic() + max(1, self._ttl), serialized)
