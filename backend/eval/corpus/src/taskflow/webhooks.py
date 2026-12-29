"""Signed webhook delivery with timestamp replay protection and circuit breaking."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import hashlib
import hmac
import json
import time
from typing import Any

from taskflow.config import (
    CIRCUIT_BREAKER_RESET_SECONDS,
    CIRCUIT_BREAKER_THRESHOLD,
    SIGNATURE_HEADER_NAME,
    TIMESTAMP_HEADER_NAME,
    WEBHOOK_MAX_SKEW_SECONDS,
    WEBHOOK_TIMEOUT_SECONDS,
)
from taskflow.retry import classify_http_status

HttpPostFunc = Callable[[str, bytes, dict[str, str], float], Awaitable[int]]


class WebhookVerificationError(ValueError):
    """Raised when an incoming webhook signature or timestamp fails validation."""


class WebhookDeliveryError(RuntimeError):
    """Raised when a remote webhook endpoint returns a non-2xx status code."""

    def __init__(self, endpoint_url: str, status_code: int) -> None:
        self.endpoint_url = endpoint_url
        self.status_code = status_code
        self.retryable = classify_http_status(status_code)
        super().__init__(
            f"Webhook delivery to {endpoint_url} failed with HTTP {status_code} "
            f"(retryable={self.retryable})"
        )


class CircuitOpenError(RuntimeError):
    """Raised when delivery is short-circuited for an unhealthy webhook endpoint."""

    def __init__(self, endpoint_url: str, retry_after_seconds: float) -> None:
        self.endpoint_url = endpoint_url
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"Circuit breaker open for {endpoint_url}; retry in {retry_after_seconds:.1f}s"
        )


def compute_webhook_signature(secret: str, timestamp: int, raw_body: bytes) -> str:
    """Sign '{timestamp}.{raw_body}' using HMAC-SHA256 with versioned prefix v1=."""
    signed_payload = f"{timestamp}.".encode("utf-8") + raw_body
    digest = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_webhook_signature(
    secret: str,
    timestamp_header: str,
    signature_header: str,
    raw_body: bytes,
    *,
    now: int | None = None,
    max_skew_seconds: int = WEBHOOK_MAX_SKEW_SECONDS,
) -> bool:
    """Validate replay window and constant-time HMAC signature on a webhook payload."""
    try:
        timestamp = int(timestamp_header)
    except (TypeError, ValueError) as exc:
        raise WebhookVerificationError("Invalid X-TaskFlow-Timestamp header") from exc

    current_ts = int(time.time()) if now is None else now
    if abs(current_ts - timestamp) > max_skew_seconds:
        raise WebhookVerificationError(
            f"Webhook timestamp outside allowed skew of {max_skew_seconds}s"
        )

    expected = compute_webhook_signature(secret, timestamp, raw_body)
    if not hmac.compare_digest(expected, signature_header.strip()):
        raise WebhookVerificationError("Webhook signature mismatch")
    return True


@dataclass(slots=True)
class _EndpointCircuit:
    consecutive_failures: int = 0
    state: str = "closed"
    opened_at: float = 0.0


class WebhookCircuitBreaker:
    """Trips open after repeated endpoint failures and probes after reset timeout."""

    def __init__(
        self,
        failure_threshold: int = CIRCUIT_BREAKER_THRESHOLD,
        reset_timeout_seconds: int = CIRCUIT_BREAKER_RESET_SECONDS,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout_seconds = reset_timeout_seconds
        self._circuits: dict[str, _EndpointCircuit] = {}

    def before_call(self, endpoint_url: str, *, now: float | None = None) -> None:
        """Allow call in closed/half_open state, or raise CircuitOpenError while open."""
        ts = time.monotonic() if now is None else now
        circuit = self._circuits.setdefault(endpoint_url, _EndpointCircuit())
        if circuit.state == "open":
            elapsed = ts - circuit.opened_at
            if elapsed < self.reset_timeout_seconds:
                raise CircuitOpenError(endpoint_url, self.reset_timeout_seconds - elapsed)
            circuit.state = "half_open"

    def record_success(self, endpoint_url: str) -> None:
        """Close the circuit and reset failure counters after a successful 2xx reply."""
        circuit = self._circuits.setdefault(endpoint_url, _EndpointCircuit())
        circuit.consecutive_failures = 0
        circuit.state = "closed"
        circuit.opened_at = 0.0

    def record_failure(self, endpoint_url: str, *, now: float | None = None) -> None:
        """Increment failures and trip open once failure_threshold is reached."""
        ts = time.monotonic() if now is None else now
        circuit = self._circuits.setdefault(endpoint_url, _EndpointCircuit())
        circuit.consecutive_failures += 1
        if circuit.state == "half_open" or circuit.consecutive_failures >= self.failure_threshold:
            circuit.state = "open"
            circuit.opened_at = ts


class WebhookDispatcher:
    """Serializes, signs, and delivers job lifecycle events to tenant webhooks."""

    def __init__(
        self,
        signing_secret: str,
        endpoint_lookup: Callable[[str, str], Awaitable[list[str]]],
        http_post: HttpPostFunc,
        *,
        circuit_breaker: WebhookCircuitBreaker | None = None,
        timeout_seconds: float = WEBHOOK_TIMEOUT_SECONDS,
    ) -> None:
        self.signing_secret = signing_secret
        self.endpoint_lookup = endpoint_lookup
        self.http_post = http_post
        self.circuit_breaker = circuit_breaker or WebhookCircuitBreaker()
        self.timeout_seconds = timeout_seconds

    async def deliver(self, endpoint_url: str, event_type: str, data: dict[str, Any]) -> int:
        """Deliver one signed event envelope guarded by the endpoint circuit breaker."""
        self.circuit_breaker.before_call(endpoint_url)
        timestamp = int(time.time())
        body = json.dumps(
            {"event": event_type, "timestamp": timestamp, "data": data},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            TIMESTAMP_HEADER_NAME: str(timestamp),
            SIGNATURE_HEADER_NAME: compute_webhook_signature(self.signing_secret, timestamp, body),
        }
        status_code = await self.http_post(endpoint_url, body, headers, self.timeout_seconds)
        if 200 <= status_code < 300:
            self.circuit_breaker.record_success(endpoint_url)
            return status_code
        self.circuit_breaker.record_failure(endpoint_url)
        raise WebhookDeliveryError(endpoint_url, status_code)

    async def emit_event(self, tenant_id: str, event_type: str, data: dict[str, Any]) -> list[int]:
        """Fan out an event to all active webhook endpoints subscribed by tenant_id."""
        endpoints = await self.endpoint_lookup(tenant_id, event_type)
        statuses: list[int] = []
        for endpoint_url in endpoints:
            statuses.append(await self.deliver(endpoint_url, event_type, data))
        return statuses
