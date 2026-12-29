"""Retry classification, capped exponential backoff, and dead-letter policy."""

from dataclasses import dataclass
import random

from taskflow.config import DEFAULT_MAX_ATTEMPTS


class NonRetryableJobError(Exception):
    """Signals a permanent business or schema failure that must skip retries."""


class TransientJobError(Exception):
    """Signals a temporary dependency outage safe to retry with backoff."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Parameters controlling capped exponential backoff with multiplicative jitter."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    base_delay_seconds: float = 2.0
    max_delay_seconds: float = 300.0
    backoff_factor: float = 2.0
    jitter_fraction: float = 0.25


def is_retryable_exception(exc: BaseException) -> bool:
    """Return True only when re-running the job may succeed later."""
    if isinstance(exc, (NonRetryableJobError, ValueError, KeyError, TypeError)):
        return False
    return isinstance(exc, (TransientJobError, TimeoutError, ConnectionError, OSError))


def classify_http_status(status_code: int) -> bool:
    """Treat timeouts (408), throttling (429), and 5xx responses as retryable."""
    return status_code in (408, 429) or 500 <= status_code <= 599


def compute_backoff_delay(
    attempt: int,
    policy: RetryPolicy,
    rng: random.Random | None = None,
) -> float:
    """Calculate bounded exponential backoff delay in seconds for the given attempt."""
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    if policy.base_delay_seconds <= 0 or policy.max_delay_seconds <= 0:
        raise ValueError("backoff delays must be positive")
    if policy.backoff_factor < 1.0:
        raise ValueError("backoff_factor must be >= 1.0")
    if not (0.0 <= policy.jitter_fraction < 1.0):
        raise ValueError("jitter_fraction must be in [0.0, 1.0)")

    exponent = max(0, attempt - 1)
    raw_delay = min(
        policy.max_delay_seconds,
        policy.base_delay_seconds * (policy.backoff_factor**exponent),
    )
    generator = rng or random.Random()
    jitter_multiplier = generator.uniform(
        1.0 - policy.jitter_fraction,
        1.0 + policy.jitter_fraction,
    )
    jittered = raw_delay * jitter_multiplier
    return max(0.1, min(policy.max_delay_seconds, round(jittered, 3)))


def should_dead_letter(attempt: int, exc: BaseException, policy: RetryPolicy) -> bool:
    """Return True when a failing job must move to the dead-letter queue."""
    if not is_retryable_exception(exc):
        return True
    return attempt >= policy.max_attempts
