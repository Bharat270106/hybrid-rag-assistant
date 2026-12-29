# TaskFlow

TaskFlow is a reliable, multi-tenant distributed job queue and webhook delivery service written in Python (FastAPI) and backed by PostgreSQL. It focuses on fenced lease execution, idempotent submission, bounded exponential backoff, dead-letter recovery, and HMAC-signed webhooks.

## Core Capabilities

- **Priority queues:** `critical`, `default`, and `bulk` ordered transactionally via `FOR UPDATE SKIP LOCKED`.
- **Idempotent ingestion:** Unique partial index `uq_jobs_tenant_idempotency` deduplicates repeated submissions sharing `(tenant_id, idempotency_key)`.
- **Safe concurrency:** Lease tokens fence every completion, retry, and dead-letter transition against zombie workers.
- **Stampede-resistant caching:** In-memory LRU/TTL `JobStatusCache` with singleflight coalescing and expiry jitter.
- **Resilient webhooks:** Versioned `v1=` HMAC-SHA256 signatures, 300-second replay window, and per-endpoint circuit breaking.

## Repository Layout

- `src/taskflow/config.py` — Defaults, environment parsing, and `validate_settings` invariants.
- `src/taskflow/auth.py` — API key parsing (`X-TaskFlow-Key` / Bearer), HMAC hashing, and scopes.
- `src/taskflow/rate_limiter.py` — Per-tenant `SlidingTokenBucketLimiter` and `Retry-After` headers.
- `src/taskflow/cache.py` — Bounded `JobStatusCache` with singleflight and invalidation helpers.
- `src/taskflow/retry.py` — Exception/HTTP retry classification, backoff formula, and DLQ decision logic.
- `src/taskflow/queue.py` — `JobQueueService`, payload size validation, and repository protocol.
- `src/taskflow/worker.py` — `TaskWorker` execution loop, lease fencing, and stale lease reclamation.
- `src/taskflow/webhooks.py` — `WebhookDispatcher`, signature verification, and `WebhookCircuitBreaker`.
- `src/taskflow/db/schema.sql` — PostgreSQL tables and partial indexes.
- `src/taskflow/db/queries.py` — Parameterized SQL statements for claims, retries, and DLQ moves.
- `src/taskflow/api/jobs.py` — `/v1/jobs` and `/v1/dlq/{job_id}/requeue` FastAPI routes.
- `src/taskflow/api/health.py` — `/health/live` and `/health/ready` probes.

## API Summary

| Method & Path | Scope | Success | Purpose |
| --- | --- | --- | --- |
| `POST /v1/jobs` | `jobs:write` | `202` | Submit an asynchronous job with optional idempotency key. |
| `GET /v1/jobs/{job_id}` | `jobs:read` | `200` | Poll tenant-scoped job status through `JobStatusCache`. |
| `POST /v1/dlq/{job_id}/requeue` | `admin:dlq` | `200` | Return a dead-lettered job to `pending`. |
| `GET /health/live` | none | `200` | Lightweight process liveness probe. |
| `GET /health/ready` | none | `200` / `503` | Database, queue depth, expired lease, and cache health check. |

## Documentation

- [Architecture](docs/architecture.md) — Lifecycle state machine, fencing, and PostgreSQL design rationale.
- [Retrieval and Caching](docs/retrieval_and_caching.md) — Singleflight coalescing, jitter, and invalidation.
- [Security](docs/security.md) — Key hashing, scopes, webhook replay protection, and tenant isolation.
- [Configuration](docs/configuration.md) — Environment variables, bounds, and tuning presets.
- [Runbook](docs/runbook.md) — DLQ triage, stale leases, circuit breakers, and readiness alerts.
