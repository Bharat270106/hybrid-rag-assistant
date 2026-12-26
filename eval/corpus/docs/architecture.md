# TaskFlow Architecture

TaskFlow is a multi-tenant distributed job scheduling and signed webhook delivery service built on FastAPI and PostgreSQL. It prioritizes transactional durability and predictable failure recovery over in-memory message broker complexity.

## Lifecycle Overview

Every job moves through a deterministic state machine persisted in PostgreSQL (`jobs.status`):

1. `pending` — Created by `POST /v1/jobs` after API key authentication, rate limiting, queue validation, and payload size checks.
2. `leased` — Claimed atomically by a `TaskWorker` using `CLAIM_JOBS_SQL` with a unique `lease_token` UUID and `lease_expires_at` deadline.
3. `succeeded` — Finalized only when both `lease_token` and `status = 'leased'` still match, preventing split-brain double completion.
4. `retrying` — Scheduled back onto the queue after a retryable failure or stale lease recovery with exponential backoff and jitter.
5. `dead_letter` — Moved permanently into `dead_letter_entries` once retries are exhausted or a non-retryable error occurs.

```text
Client -> API (/v1/jobs) -> Auth -> Rate Limiter -> JobQueueService -> PostgreSQL (jobs)
                                                            |
                                                      JobStatusCache (invalidate)
                                                            |
TaskWorker -> CLAIM_JOBS_SQL (SKIP LOCKED) -> Handler -> Retry / DLQ -> WebhookDispatcher
```

## Why PostgreSQL Over Redis Streams

TaskFlow intentionally uses PostgreSQL `FOR UPDATE SKIP LOCKED` rather than maintaining a separate Redis Streams cluster. Storing jobs, attempt records, idempotency constraints, and dead-letter entries in one ACID database guarantees that enqueueing, lease fencing, and DLQ archival never diverge during partial network failures. Partial indexes (`idx_jobs_claimable` and `idx_jobs_expired_leases`) keep claim scans fast even when historical `succeeded` rows grow large.

## Priority Queues and Fairness

Jobs are routed into one of three queues defined in `PRIORITY_QUEUES`: `critical`, `default`, and `bulk`. During batch claiming, `CLAIM_JOBS_SQL` orders candidate rows by queue rank (`array_position`), then descending numeric `priority`, then `available_at` and `created_at`. This guarantees urgent customer-facing workflows are never starved by low-priority bulk backfills while preserving FIFO order within the same priority band.

## Fencing and At-Least-Once Execution

TaskFlow guarantees at-least-once execution. If a worker crashes mid-handler or stalls past `DEFAULT_LEASE_TTL_SECONDS`, `reclaim_stale_leases` invokes `REQUEUE_EXPIRED_LEASES_SQL` so another worker can pick up the job. Because every completion, retry, and dead-letter SQL statement checks `WHERE id = %s AND lease_token = %s AND status = 'leased'`, a slow zombie worker wakes up to zero updated rows and raises `JobLeaseLostError` instead of overwriting newer state.

## Webhook Fan-Out

After each terminal or retry transition, `TaskWorker` emits signed lifecycle events (`job.succeeded`, `job.retrying`, `job.dead_lettered`) through `WebhookDispatcher`. Each downstream endpoint is isolated behind its own `WebhookCircuitBreaker` so a single customer outage never blocks delivery to healthy tenants.
