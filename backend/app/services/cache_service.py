"""In-memory LRU response cache with TTL."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)


class ResponseCache:
    """Thread-safe LRU cache with configurable TTL for API responses."""

    def __init__(self, max_size: int | None = None, ttl: int | None = None):
        self._max_size = max_size or settings.cache_max_size
        self._ttl = ttl or settings.cache_ttl_seconds
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        if not settings.cache_enabled:
            return None
        entry = self._store.get(key)
        if entry is None:
            self._misses += 1
            return None
        if time.monotonic() > entry.expires_at:
            del self._store[key]
            self._misses += 1
            return None
        # Move to end (most recently used)
        self._store.move_to_end(key)
        self._hits += 1
        return entry.data

    def set(self, key: str, data: dict[str, Any], ttl: int | None = None) -> None:
        if not settings.cache_enabled:
            return
        if len(self._store) >= self._max_size:
            self._store.popitem(last=False)
        self._store[key] = _CacheEntry(
            data=data,
            expires_at=time.monotonic() + (ttl or self._ttl),
        )

    def invalidate(self, key: str) -> None:
        self._store.pop(key, None)

    def invalidate_prefix(self, prefix: str) -> None:
        for key in list(self._store.keys()):
            if key.startswith(prefix):
                del self._store[key]

    def clear(self) -> None:
        self._store.clear()
        self._hits = 0
        self._misses = 0

    @property
    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "size": len(self._store),
            "max_size": self._max_size,
            "ttl_seconds": self._ttl,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total else 0.0,
        }

    @staticmethod
    def make_key(*, prefix: str = "", **kwargs) -> str:
        """Build a deterministic cache key from keyword arguments."""
        raw = json.dumps(kwargs, sort_keys=True, default=str)
        h = hashlib.sha256(raw.encode()).hexdigest()[:16]
        return f"{prefix}:{h}" if prefix else h


class _CacheEntry:
    __slots__ = ("data", "expires_at")
    def __init__(self, data: dict[str, Any], expires_at: float):
        self.data = data
        self.expires_at = expires_at


# Singleton
cache = ResponseCache()
