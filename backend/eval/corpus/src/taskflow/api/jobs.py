"""FastAPI endpoints for job submission, status polling, and DLQ requeue."""

from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from taskflow.auth import (
    ApiKeyRecord,
    AuthenticationError,
    extract_bearer_or_header_key,
    verify_api_key_token,
)
from taskflow.cache import JobStatusCache
from taskflow.config import DEFAULT_MAX_ATTEMPTS, DEFAULT_QUEUE_NAME
from taskflow.queue import (
    EnqueueRequest,
    InvalidQueueNameError,
    JobQueueService,
    PayloadTooLargeError,
    QueueFullError,
)
from taskflow.rate_limiter import (
    RateLimitExceededError,
    SlidingTokenBucketLimiter,
    build_rate_limit_headers,
)

router = APIRouter(prefix="/v1", tags=["jobs"])


class CreateJobRequest(BaseModel):
    """Request payload for submitting an asynchronous TaskFlow job."""

    job_type: str = Field(min_length=1, max_length=128)
    payload: dict[str, Any]
    queue_name: str = DEFAULT_QUEUE_NAME
    priority: int = Field(default=0, ge=0, le=100)
    idempotency_key: str | None = Field(default=None, max_length=128)
    max_attempts: int = Field(default=DEFAULT_MAX_ATTEMPTS, ge=1, le=20)


class JobStatusResponse(BaseModel):
    """Public status envelope returned by submission and polling endpoints."""

    job_id: str
    tenant_id: str
    queue_name: str
    status: str
    attempt: int
    max_attempts: int
    last_error: str | None = None


def build_http_error_response(exc: Exception) -> JSONResponse:
    """Translate domain errors into consistent HTTP status codes and headers."""
    if isinstance(exc, AuthenticationError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "detail": exc.message},
        )
    if isinstance(exc, RateLimitExceededError):
        headers = {"Retry-After": str(max(1, int(exc.retry_after_seconds) + 1))}
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"error": "rate_limit_exceeded", "detail": str(exc)},
            headers=headers,
        )
    if isinstance(exc, PayloadTooLargeError):
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content={"error": "payload_too_large", "detail": str(exc)},
        )
    if isinstance(exc, InvalidQueueNameError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "invalid_queue", "detail": str(exc)},
        )
    if isinstance(exc, QueueFullError):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "queue_full", "detail": str(exc)},
        )
    raise exc


async def _authenticate(
    headers: Mapping[str, str],
    key_lookup: dict[str, ApiKeyRecord],
    pepper: str,
    required_scope: str,
) -> ApiKeyRecord:
    raw_key = extract_bearer_or_header_key(headers)
    record = key_lookup.get(raw_key[:16])
    return verify_api_key_token(raw_key, record, pepper=pepper, required_scope=required_scope)


@router.post("/jobs", response_model=JobStatusResponse, status_code=status.HTTP_202_ACCEPTED)
async def enqueue_job(body: CreateJobRequest, request: Request) -> JSONResponse:
    """Authenticate, rate-limit, validate, and enqueue a job for async execution."""
    queue_service: JobQueueService = request.app.state.queue_service
    limiter: SlidingTokenBucketLimiter = request.app.state.rate_limiter
    key_store: dict[str, ApiKeyRecord] = request.app.state.api_keys
    pepper: str = request.app.state.settings.api_key_pepper

    try:
        api_key = await _authenticate(request.headers, key_store, pepper, "jobs:write")
        decision = limiter.consume(api_key.tenant_id)
        job = await queue_service.enqueue(
            EnqueueRequest(
                tenant_id=api_key.tenant_id,
                job_type=body.job_type,
                payload=body.payload,
                queue_name=body.queue_name,
                priority=body.priority,
                idempotency_key=body.idempotency_key,
                max_attempts=body.max_attempts,
            )
        )
    except (
        AuthenticationError,
        RateLimitExceededError,
        PayloadTooLargeError,
        InvalidQueueNameError,
        QueueFullError,
    ) as exc:
        return build_http_error_response(exc)

    response = JobStatusResponse(
        job_id=job.job_id,
        tenant_id=job.tenant_id,
        queue_name=job.queue_name,
        status=job.status,
        attempt=job.attempt,
        max_attempts=job.max_attempts,
    )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content=response.model_dump(),
        headers=build_rate_limit_headers(decision),
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, request: Request) -> dict[str, Any]:
    """Return tenant-scoped job status through the stampede-safe LRU/TTL cache."""
    cache: JobStatusCache = request.app.state.job_cache
    queue_service: JobQueueService = request.app.state.queue_service
    key_store: dict[str, ApiKeyRecord] = request.app.state.api_keys
    pepper: str = request.app.state.settings.api_key_pepper

    api_key = await _authenticate(request.headers, key_store, pepper, "jobs:read")
    record = await cache.get_or_fetch(
        api_key.tenant_id,
        job_id,
        lambda: queue_service.repository.fetch_job(api_key.tenant_id, job_id),
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return record


@router.post("/dlq/{job_id}/requeue")
async def requeue_dead_letter_job(job_id: str, request: Request) -> dict[str, str]:
    """Requeue a dead-lettered job; requires the admin:dlq scope."""
    queue_service: JobQueueService = request.app.state.queue_service
    key_store: dict[str, ApiKeyRecord] = request.app.state.api_keys
    pepper: str = request.app.state.settings.api_key_pepper

    api_key = await _authenticate(request.headers, key_store, pepper, "admin:dlq")
    requeued = await queue_service.requeue_from_dlq(api_key.tenant_id, job_id)
    if not requeued:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found in dead-letter queue",
        )
    return {"job_id": job_id, "status": "pending"}
