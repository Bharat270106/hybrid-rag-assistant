"""Liveness and dependency-aware readiness probes for TaskFlow."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from taskflow.cache import JobStatusCache

LIVENESS_TIMEOUT_SECONDS = 2.0
MAX_HEALTHY_QUEUE_DEPTH = 5_000
MAX_HEALTHY_EXPIRED_LEASES = 25

router = APIRouter(prefix="/health", tags=["health"])


@dataclass(frozen=True, slots=True)
class HealthReport:
    """Structured health snapshot returned by the readiness endpoint."""

    status: str
    database_ok: bool
    queue_depth: int
    expired_leases: int
    cache_stats: dict[str, int | float]
    degraded_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "database_ok": self.database_ok,
            "queue_depth": self.queue_depth,
            "expired_leases": self.expired_leases,
            "cache": self.cache_stats,
            "degraded_reasons": list(self.degraded_reasons),
        }


def evaluate_readiness(
    *,
    database_ok: bool,
    queue_depth: int,
    expired_leases: int,
    cache_stats: dict[str, int | float],
) -> HealthReport:
    """Classify TaskFlow as healthy, degraded, or unhealthy from dependency metrics."""
    if not database_ok:
        return HealthReport(
            status="unhealthy",
            database_ok=False,
            queue_depth=queue_depth,
            expired_leases=expired_leases,
            cache_stats=cache_stats,
            degraded_reasons=("database_unreachable",),
        )

    reasons: list[str] = []
    if queue_depth > MAX_HEALTHY_QUEUE_DEPTH:
        reasons.append(f"queue_depth_high:{queue_depth}>{MAX_HEALTHY_QUEUE_DEPTH}")
    if expired_leases > MAX_HEALTHY_EXPIRED_LEASES:
        reasons.append(f"expired_leases_high:{expired_leases}>{MAX_HEALTHY_EXPIRED_LEASES}")

    overall = "degraded" if reasons else "healthy"
    return HealthReport(
        status=overall,
        database_ok=True,
        queue_depth=queue_depth,
        expired_leases=expired_leases,
        cache_stats=cache_stats,
        degraded_reasons=tuple(reasons),
    )


@router.get("/live")
async def liveness_probe() -> dict[str, str]:
    """Return alive immediately without hitting external dependencies."""
    return {"status": "alive"}


@router.get("/ready")
async def readiness_probe(request: Request) -> JSONResponse:
    """Check PostgreSQL reachability, queue backlog, expired leases, and cache stats."""
    db_ping: Callable[[], Awaitable[tuple[int, int]]] = request.app.state.readiness_check
    cache: JobStatusCache = request.app.state.job_cache

    database_ok = False
    queue_depth = 0
    expired_leases = 0
    try:
        queue_depth, expired_leases = await asyncio.wait_for(
            db_ping(),
            timeout=LIVENESS_TIMEOUT_SECONDS,
        )
        database_ok = True
    except (TimeoutError, OSError, RuntimeError):
        database_ok = False

    report = evaluate_readiness(
        database_ok=database_ok,
        queue_depth=queue_depth,
        expired_leases=expired_leases,
        cache_stats=cache.stats(),
    )
    http_status = (
        status.HTTP_503_SERVICE_UNAVAILABLE
        if report.status == "unhealthy"
        else status.HTTP_200_OK
    )
    return JSONResponse(status_code=http_status, content=report.to_dict())
