"""LRU + TTL job status cache with expiry jitter and singleflight coalescing."""

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import random
import time
from typing import Any

from taskflow.config import JOB_CACHE_TTL_SECONDS


def build_job_cache_key(tenant_id: str, job_id: str) -> str:
    """Build a tenant-scoped cache key for job status lookups."""
    return f"tf:job:{tenant_id}:{job_id}"


@dataclass(slots=True)
class CacheEntry:
    """Single cached payload with monotonic expiry timestamp."""

    value: dict[str, Any]
    expires_at: float
    hit_count: int = 0


class JobStatusCache:
    """Bounded LRU status cache that prevents stampedes via in-flight coalescing."""

    def __init__(
        self,
        max_entries: int = 4096,
        ttl_seconds: int = JOB_CACHE_TTL_SECONDS,
        jitter_ratio: float = 0.15,
        rng: random.Random | None = None,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if not (0.0 <= jitter_ratio < 0.5):
            raise ValueError("jitter_ratio must be in [0.0, 0.5)")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.jitter_ratio = jitter_ratio
        self._rng = rng or random.Random()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._inflight: dict[str, asyncio.Future[dict[str, Any] | None]] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _compute_expiry(self, now: float) -> float:
        factor = self._rng.uniform(1.0 - self.jitter_ratio, 1.0 + self.jitter_ratio)
        return now + (self.ttl_seconds * factor)

    def get(self, key: str, *, now: float | None = None) -> dict[str, Any] | None:
        """Return a fresh cached value and refresh its LRU recency."""
        ts = time.monotonic() if now is None else now
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        if ts >= entry.expires_at:
            del self._entries[key]
            self.misses += 1
            return None
        entry.hit_count += 1
        self.hits += 1
        self._entries.move_to_end(key)
        return dict(entry.value)

    def set(self, key: str, value: dict[str, Any], *, now: float | None = None) -> None:
        """Insert or update a cached job record, evicting the oldest entry if full."""
        ts = time.monotonic() if now is None else now
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1
        self._entries[key] = CacheEntry(value=dict(value), expires_at=self._compute_expiry(ts))

    def invalidate_job(self, tenant_id: str, job_id: str) -> bool:
        """Explicitly remove a job entry after state transitions."""
        key = build_job_cache_key(tenant_id, job_id)
        return self._entries.pop(key, None) is not None

    async def get_or_fetch(
        self,
        tenant_id: str,
        job_id: str,
        loader: Callable[[], Awaitable[dict[str, Any] | None]],
    ) -> dict[str, Any] | None:
        """Fetch job status with singleflight coalescing on concurrent cache misses."""
        key = build_job_cache_key(tenant_id, job_id)
        cached = self.get(key)
        if cached is not None:
            return cached

        pending = self._inflight.get(key)
        if pending is not None:
            return await asyncio.shield(pending)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any] | None] = loop.create_future()
        self._inflight[key] = future
        try:
            loaded = await loader()
            if loaded is not None:
                self.set(key, loaded)
            future.set_result(loaded)
            return loaded
        except Exception as exc:
            future.set_exception(exc)
            raise
        finally:
            self._inflight.pop(key, None)

    def stats(self) -> dict[str, int | float]:
        """Expose hit/miss telemetry for health checks and dashboards."""
        total = self.hits + self.misses
        hit_rate = round(self.hits / total, 4) if total > 0 else 0.0
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": hit_rate,
        }
