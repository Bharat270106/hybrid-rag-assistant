"""Per-tenant token bucket rate limiter with burst allowance and retry headers."""

from dataclasses import dataclass
import math
import time

from taskflow.config import RATE_LIMIT_BURST_MULTIPLIER, RATE_LIMIT_REQUESTS_PER_MIN


class RateLimitExceededError(RuntimeError):
    """Raised when a tenant exhausts available tokens for the current window."""

    def __init__(self, tenant_id: str, limit_rpm: int, retry_after_seconds: float) -> None:
        self.tenant_id = tenant_id
        self.limit_rpm = limit_rpm
        self.retry_after_seconds = max(0.001, retry_after_seconds)
        super().__init__(
            f"Rate limit exceeded for tenant {tenant_id} ({limit_rpm} req/min); "
            f"retry after {self.retry_after_seconds:.2f}s"
        )


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of attempting to consume tokens for one API request."""

    allowed: bool
    limit_rpm: int
    remaining_tokens: int
    retry_after_seconds: float


@dataclass(slots=True)
class _BucketState:
    tokens: float
    last_refill_ts: float


class SlidingTokenBucketLimiter:
    """In-memory token bucket limiter keyed by tenant_id."""

    def __init__(
        self,
        requests_per_minute: int = RATE_LIMIT_REQUESTS_PER_MIN,
        burst_multiplier: float = RATE_LIMIT_BURST_MULTIPLIER,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if burst_multiplier < 1.0:
            raise ValueError("burst_multiplier must be >= 1.0")
        self.requests_per_minute = requests_per_minute
        self.burst_multiplier = burst_multiplier
        self.refill_rate_per_sec = requests_per_minute / 60.0
        self.burst_capacity = float(requests_per_minute) * burst_multiplier
        self._buckets: dict[str, _BucketState] = {}

    def consume(
        self,
        tenant_id: str,
        cost: float = 1.0,
        *,
        now: float | None = None,
        raise_on_limit: bool = True,
    ) -> RateLimitDecision:
        """Attempt to spend cost tokens for tenant_id, refilling lazily."""
        if cost <= 0:
            raise ValueError("cost must be positive")
        ts = time.monotonic() if now is None else now
        bucket = self._buckets.get(tenant_id)
        if bucket is None:
            bucket = _BucketState(tokens=self.burst_capacity, last_refill_ts=ts)
            self._buckets[tenant_id] = bucket
        else:
            elapsed = max(0.0, ts - bucket.last_refill_ts)
            bucket.tokens = min(
                self.burst_capacity,
                bucket.tokens + elapsed * self.refill_rate_per_sec,
            )
            bucket.last_refill_ts = ts

        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return RateLimitDecision(
                allowed=True,
                limit_rpm=self.requests_per_minute,
                remaining_tokens=int(math.floor(bucket.tokens)),
                retry_after_seconds=0.0,
            )

        deficit = cost - bucket.tokens
        retry_after = deficit / self.refill_rate_per_sec
        decision = RateLimitDecision(
            allowed=False,
            limit_rpm=self.requests_per_minute,
            remaining_tokens=0,
            retry_after_seconds=retry_after,
        )
        if raise_on_limit:
            raise RateLimitExceededError(
                tenant_id=tenant_id,
                limit_rpm=self.requests_per_minute,
                retry_after_seconds=retry_after,
            )
        return decision

    def prune_idle_buckets(
        self,
        max_idle_seconds: float = 900.0,
        *,
        now: float | None = None,
    ) -> int:
        """Remove inactive tenant buckets to bound memory usage."""
        ts = time.monotonic() if now is None else now
        stale = [
            tenant_id
            for tenant_id, state in self._buckets.items()
            if (ts - state.last_refill_ts) >= max_idle_seconds
        ]
        for tenant_id in stale:
            del self._buckets[tenant_id]
        return len(stale)


def build_rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    """Serialize standard rate limit headers including Retry-After when rejected."""
    headers = {
        "X-RateLimit-Limit": str(decision.limit_rpm),
        "X-RateLimit-Remaining": str(decision.remaining_tokens),
    }
    if not decision.allowed:
        headers["Retry-After"] = str(max(1, math.ceil(decision.retry_after_seconds)))
    return headers
