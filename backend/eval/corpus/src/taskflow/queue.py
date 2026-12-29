"""Job enqueueing, payload validation, idempotency, and lease-aware queue operations."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from typing import Any, Protocol
import uuid

from taskflow.cache import JobStatusCache
from taskflow.config import (
    DEFAULT_LEASE_TTL_SECONDS,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_QUEUE_NAME,
    MAX_PAYLOAD_BYTES,
    PRIORITY_QUEUES,
)


class QueueFullError(RuntimeError):
    """Raised when a queue exceeds its configured backlog limit."""


class PayloadTooLargeError(ValueError):
    """Raised when a serialized job payload exceeds MAX_PAYLOAD_BYTES."""


class InvalidQueueNameError(ValueError):
    """Raised when a job targets an unknown queue name."""


@dataclass(frozen=True, slots=True)
class QueuedJob:
    """In-memory representation of a row leased or fetched from the jobs table."""

    job_id: str
    tenant_id: str
    queue_name: str
    job_type: str
    payload: dict[str, Any]
    status: str
    priority: int = 0
    attempt: int = 0
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    idempotency_key: str | None = None
    lease_token: str | None = None


@dataclass(frozen=True, slots=True)
class EnqueueRequest:
    """Validated input for inserting a new asynchronous job."""

    tenant_id: str
    job_type: str
    payload: dict[str, Any]
    queue_name: str = DEFAULT_QUEUE_NAME
    priority: int = 0
    idempotency_key: str | None = None
    max_attempts: int = DEFAULT_MAX_ATTEMPTS


class JobRepository(Protocol):
    """Storage abstraction backed by PostgreSQL queries in db/queries.py."""

    async def insert_job_idempotent(self, request: EnqueueRequest, job_id: str) -> QueuedJob: ...
    async def get_queue_depth(self, queue_name: str) -> int: ...
    async def claim_next_batch(
        self, queues: tuple[str, ...], batch_size: int, lease_ttl_seconds: int
    ) -> list[QueuedJob]: ...
    async def mark_succeeded(self, job_id: str, lease_token: str) -> bool: ...
    async def schedule_retry(
        self, job_id: str, lease_token: str, delay_seconds: float, error_message: str
    ) -> bool: ...
    async def move_to_dead_letter(
        self, job_id: str, lease_token: str, reason: str, retention_days: int
    ) -> bool: ...
    async def requeue_expired_leases(self) -> int: ...
    async def requeue_dead_letter(self, tenant_id: str, job_id: str) -> bool: ...
    async def fetch_job(self, tenant_id: str, job_id: str) -> dict[str, Any] | None: ...


def validate_payload_size(
    payload: Mapping[str, Any],
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> int:
    """Return canonical UTF-8 JSON byte size or raise PayloadTooLargeError."""
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > max_bytes:
        raise PayloadTooLargeError(
            f"Job payload size ({len(encoded)} bytes) exceeds limit of {max_bytes} bytes"
        )
    return len(encoded)


class JobQueueService:
    """Coordinates enqueue validation, idempotency, queue caps, and cache invalidation."""

    def __init__(
        self,
        repository: JobRepository,
        cache: JobStatusCache,
        *,
        max_queue_depth: int = 50_000,
        max_payload_bytes: int = MAX_PAYLOAD_BYTES,
        lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
    ) -> None:
        self.repository = repository
        self.cache = cache
        self.max_queue_depth = max_queue_depth
        self.max_payload_bytes = max_payload_bytes
        self.lease_ttl_seconds = lease_ttl_seconds

    async def enqueue(self, request: EnqueueRequest) -> QueuedJob:
        """Validate and persist a job while enforcing queue depth and idempotency."""
        if request.queue_name not in PRIORITY_QUEUES:
            raise InvalidQueueNameError(
                f"Unknown queue {request.queue_name!r}; expected one of {PRIORITY_QUEUES}"
            )
        validate_payload_size(request.payload, max_bytes=self.max_payload_bytes)
        depth = await self.repository.get_queue_depth(request.queue_name)
        if depth >= self.max_queue_depth:
            raise QueueFullError(
                f"Queue {request.queue_name!r} reached cap ({depth}/{self.max_queue_depth})"
            )

        job = await self.repository.insert_job_idempotent(request, str(uuid.uuid4()))
        self.cache.invalidate_job(job.tenant_id, job.job_id)
        return job

    async def requeue_from_dlq(self, tenant_id: str, job_id: str) -> bool:
        """Move a dead-lettered job back to pending and clear any stale cache entry."""
        requeued = await self.repository.requeue_dead_letter(tenant_id, job_id)
        if requeued:
            self.cache.invalidate_job(tenant_id, job_id)
        return requeued
