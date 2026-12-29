"""Asynchronous worker loop handling fenced leases, retries, DLQ, and webhooks."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import time
from typing import Any

from taskflow.cache import JobStatusCache
from taskflow.config import (
    DEAD_LETTER_RETENTION_DAYS,
    DEFAULT_LEASE_TTL_SECONDS,
    PRIORITY_QUEUES,
    WORKER_BATCH_SIZE,
)
from taskflow.queue import JobRepository, QueuedJob
from taskflow.retry import RetryPolicy, compute_backoff_delay, should_dead_letter
from taskflow.webhooks import WebhookDispatcher

JobHandler = Callable[[QueuedJob], Awaitable[dict[str, Any] | None]]


class JobLeaseLostError(RuntimeError):
    """Raised when a worker attempts to finalize a job with a stale lease_token."""


@dataclass(frozen=True, slots=True)
class WorkerResult:
    """Execution outcome emitted for telemetry and structured logs."""

    job_id: str
    outcome: str
    attempt: int
    duration_ms: float
    error_message: str | None = None
    next_retry_delay_seconds: float | None = None


class TaskWorker:
    """Claims batches of jobs from priority queues and executes registered handlers."""

    def __init__(
        self,
        repository: JobRepository,
        cache: JobStatusCache,
        webhook_dispatcher: WebhookDispatcher,
        *,
        batch_size: int = WORKER_BATCH_SIZE,
        lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        handler_timeout_seconds: float = 60.0,
        max_concurrency: int = 8,
        dlq_retention_days: int = DEAD_LETTER_RETENTION_DAYS,
    ) -> None:
        self.repository = repository
        self.cache = cache
        self.webhook_dispatcher = webhook_dispatcher
        self.batch_size = batch_size
        self.lease_ttl_seconds = lease_ttl_seconds
        self.handler_timeout_seconds = handler_timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self.dlq_retention_days = dlq_retention_days
        self._handlers: dict[str, JobHandler] = {}

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        """Bind a coroutine handler to a job_type string."""
        self._handlers[job_type] = handler

    async def process_single_job(self, job: QueuedJob) -> WorkerResult:
        """Execute one leased job, updating status with lease_token fencing."""
        if not job.lease_token:
            raise JobLeaseLostError(f"Job {job.job_id} is missing a lease_token")

        started = time.perf_counter()
        policy = RetryPolicy(max_attempts=job.max_attempts)
        handler = self._handlers.get(job.job_type)
        try:
            if handler is None:
                raise KeyError(f"No handler registered for job_type={job.job_type!r}")
            async with self._semaphore:
                await asyncio.wait_for(handler(job), timeout=self.handler_timeout_seconds)
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            reason = f"{type(exc).__name__}: {exc}"
            if should_dead_letter(job.attempt, exc, policy):
                moved = await self.repository.move_to_dead_letter(
                    job.job_id, job.lease_token, reason, self.dlq_retention_days
                )
                if not moved:
                    raise JobLeaseLostError(f"Lost lease moving {job.job_id} to DLQ") from exc
                self.cache.invalidate_job(job.tenant_id, job.job_id)
                await self.webhook_dispatcher.emit_event(
                    job.tenant_id,
                    "job.dead_lettered",
                    {"job_id": job.job_id, "attempt": job.attempt, "error": reason},
                )
                return WorkerResult(job.job_id, "dead_letter", job.attempt, duration_ms, reason)

            delay = compute_backoff_delay(job.attempt, policy)
            retried = await self.repository.schedule_retry(
                job.job_id, job.lease_token, delay, reason
            )
            if not retried:
                raise JobLeaseLostError(f"Lost lease scheduling retry for {job.job_id}") from exc
            self.cache.invalidate_job(job.tenant_id, job.job_id)
            await self.webhook_dispatcher.emit_event(
                job.tenant_id,
                "job.retrying",
                {"job_id": job.job_id, "attempt": job.attempt, "retry_delay_seconds": delay},
            )
            return WorkerResult(job.job_id, "retrying", job.attempt, duration_ms, reason, delay)

        duration_ms = (time.perf_counter() - started) * 1000.0
        completed = await self.repository.mark_succeeded(job.job_id, job.lease_token)
        if not completed:
            raise JobLeaseLostError(f"Lost lease completing job {job.job_id}")
        self.cache.invalidate_job(job.tenant_id, job.job_id)
        await self.webhook_dispatcher.emit_event(
            job.tenant_id,
            "job.succeeded",
            {"job_id": job.job_id, "attempt": job.attempt, "duration_ms": round(duration_ms, 2)},
        )
        return WorkerResult(job.job_id, "succeeded", job.attempt, duration_ms)

    async def run_once(self) -> list[WorkerResult]:
        """Claim a batch across priority queues and process them concurrently."""
        jobs = await self.repository.claim_next_batch(
            PRIORITY_QUEUES, self.batch_size, self.lease_ttl_seconds
        )
        if not jobs:
            return []
        return list(await asyncio.gather(*(self.process_single_job(job) for job in jobs)))

    async def reclaim_stale_leases(self) -> int:
        """Return expired leased jobs to retrying state for another worker."""
        return await self.repository.requeue_expired_leases()
