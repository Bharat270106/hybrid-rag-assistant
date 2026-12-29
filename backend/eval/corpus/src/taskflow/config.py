"""Centralized configuration and environment validation for TaskFlow."""

from collections.abc import Mapping
from dataclasses import dataclass
import os

DEFAULT_LEASE_TTL_SECONDS = 90
MAX_PAYLOAD_BYTES = 262_144
DEFAULT_MAX_ATTEMPTS = 5
RATE_LIMIT_REQUESTS_PER_MIN = 120
RATE_LIMIT_BURST_MULTIPLIER = 2.0
JOB_CACHE_TTL_SECONDS = 300
WEBHOOK_TIMEOUT_SECONDS = 10.0
WEBHOOK_MAX_SKEW_SECONDS = 300
IDEMPOTENCY_TTL_SECONDS = 86_400
CIRCUIT_BREAKER_THRESHOLD = 5
CIRCUIT_BREAKER_RESET_SECONDS = 30
WORKER_BATCH_SIZE = 16
WORKER_HEARTBEAT_INTERVAL_SECONDS = 15
DEAD_LETTER_RETENTION_DAYS = 30

AUTH_HEADER_NAME = "X-TaskFlow-Key"
SIGNATURE_HEADER_NAME = "X-TaskFlow-Signature"
TIMESTAMP_HEADER_NAME = "X-TaskFlow-Timestamp"
KEY_ID_PREFIX = "tf_live_"
DEFAULT_QUEUE_NAME = "default"
PRIORITY_QUEUES: tuple[str, ...] = ("critical", "default", "bulk")


class ConfigValidationError(ValueError):
    """Raised when TaskFlow environment configuration violates safety bounds."""


@dataclass(frozen=True, slots=True)
class TaskFlowSettings:
    """Validated runtime settings shared by API, worker, and webhook services."""

    database_url: str
    signing_secret: str
    api_key_pepper: str
    lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS
    max_payload_bytes: int = MAX_PAYLOAD_BYTES
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    rate_limit_rpm: int = RATE_LIMIT_REQUESTS_PER_MIN
    rate_limit_burst_multiplier: float = RATE_LIMIT_BURST_MULTIPLIER
    job_cache_ttl_seconds: int = JOB_CACHE_TTL_SECONDS
    webhook_timeout_seconds: float = WEBHOOK_TIMEOUT_SECONDS
    webhook_max_skew_seconds: int = WEBHOOK_MAX_SKEW_SECONDS
    idempotency_ttl_seconds: int = IDEMPOTENCY_TTL_SECONDS
    circuit_breaker_threshold: int = CIRCUIT_BREAKER_THRESHOLD
    circuit_breaker_reset_seconds: int = CIRCUIT_BREAKER_RESET_SECONDS
    worker_batch_size: int = WORKER_BATCH_SIZE
    worker_heartbeat_interval_seconds: int = WORKER_HEARTBEAT_INTERVAL_SECONDS
    dead_letter_retention_days: int = DEAD_LETTER_RETENTION_DAYS


def _parse_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigValidationError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigValidationError(f"{name} must be a float, got {raw!r}") from exc


def load_settings(env: Mapping[str, str] | None = None) -> TaskFlowSettings:
    """Load and validate TaskFlowSettings from process or provided environment."""
    source = os.environ if env is None else env
    database_url = source.get("TASKFLOW_DATABASE_URL", "").strip()
    signing_secret = source.get("TASKFLOW_SIGNING_SECRET", "").strip()
    api_key_pepper = source.get("TASKFLOW_API_KEY_PEPPER", "").strip()

    if not database_url:
        raise ConfigValidationError("TASKFLOW_DATABASE_URL must be configured")
    if len(signing_secret) < 16:
        raise ConfigValidationError("TASKFLOW_SIGNING_SECRET must be at least 16 characters")
    if len(api_key_pepper) < 16:
        raise ConfigValidationError("TASKFLOW_API_KEY_PEPPER must be at least 16 characters")

    settings = TaskFlowSettings(
        database_url=database_url,
        signing_secret=signing_secret,
        api_key_pepper=api_key_pepper,
        lease_ttl_seconds=_parse_int(source, "TASKFLOW_LEASE_TTL_SECONDS", DEFAULT_LEASE_TTL_SECONDS),
        max_payload_bytes=_parse_int(source, "TASKFLOW_MAX_PAYLOAD_BYTES", MAX_PAYLOAD_BYTES),
        max_attempts=_parse_int(source, "TASKFLOW_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS),
        rate_limit_rpm=_parse_int(source, "TASKFLOW_RATE_LIMIT_RPM", RATE_LIMIT_REQUESTS_PER_MIN),
        rate_limit_burst_multiplier=_parse_float(
            source, "TASKFLOW_RATE_LIMIT_BURST_MULTIPLIER", RATE_LIMIT_BURST_MULTIPLIER
        ),
        job_cache_ttl_seconds=_parse_int(
            source, "TASKFLOW_JOB_CACHE_TTL_SECONDS", JOB_CACHE_TTL_SECONDS
        ),
        webhook_timeout_seconds=_parse_float(
            source, "TASKFLOW_WEBHOOK_TIMEOUT_SECONDS", WEBHOOK_TIMEOUT_SECONDS
        ),
        webhook_max_skew_seconds=_parse_int(
            source, "TASKFLOW_WEBHOOK_MAX_SKEW_SECONDS", WEBHOOK_MAX_SKEW_SECONDS
        ),
        idempotency_ttl_seconds=_parse_int(
            source, "TASKFLOW_IDEMPOTENCY_TTL_SECONDS", IDEMPOTENCY_TTL_SECONDS
        ),
        circuit_breaker_threshold=_parse_int(
            source, "TASKFLOW_CB_THRESHOLD", CIRCUIT_BREAKER_THRESHOLD
        ),
        circuit_breaker_reset_seconds=_parse_int(
            source, "TASKFLOW_CB_RESET_SECONDS", CIRCUIT_BREAKER_RESET_SECONDS
        ),
        worker_batch_size=_parse_int(source, "TASKFLOW_WORKER_BATCH_SIZE", WORKER_BATCH_SIZE),
        worker_heartbeat_interval_seconds=_parse_int(
            source, "TASKFLOW_HEARTBEAT_INTERVAL_SECONDS", WORKER_HEARTBEAT_INTERVAL_SECONDS
        ),
        dead_letter_retention_days=_parse_int(
            source, "TASKFLOW_DLQ_RETENTION_DAYS", DEAD_LETTER_RETENTION_DAYS
        ),
    )
    validate_settings(settings)
    return settings


def validate_settings(settings: TaskFlowSettings) -> None:
    """Enforce cross-field invariants before API or worker startup."""
    if settings.lease_ttl_seconds < 10:
        raise ConfigValidationError("lease_ttl_seconds must be at least 10 seconds")
    if settings.worker_heartbeat_interval_seconds >= settings.lease_ttl_seconds:
        raise ConfigValidationError(
            "worker_heartbeat_interval_seconds must be strictly less than lease_ttl_seconds"
        )
    if not (1 <= settings.worker_batch_size <= 100):
        raise ConfigValidationError("worker_batch_size must be between 1 and 100")
    if settings.max_attempts < 1:
        raise ConfigValidationError("max_attempts must be at least 1")
    if settings.max_payload_bytes <= 0:
        raise ConfigValidationError("max_payload_bytes must be positive")
    if settings.webhook_timeout_seconds <= 0:
        raise ConfigValidationError("webhook_timeout_seconds must be positive")
    if settings.rate_limit_burst_multiplier < 1.0:
        raise ConfigValidationError("rate_limit_burst_multiplier must be >= 1.0")
