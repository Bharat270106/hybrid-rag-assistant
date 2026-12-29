# Operations Runbook

This runbook documents triage and recovery steps for the most common TaskFlow production incidents.

## Dead-Letter Queue (DLQ) Spikes

When jobs exhaust `max_attempts` or raise non-retryable exceptions (`NonRetryableJobError`, `ValueError`, `KeyError`, `TypeError`), workers call `MOVE_TO_DEAD_LETTER_SQL` and record a row in `dead_letter_entries` with `purge_after` set to `DEAD_LETTER_RETENTION_DAYS` (30 days).

1. Inspect recent failure reasons with `SELECT reason, COUNT(*) FROM dead_letter_entries GROUP BY reason ORDER BY 2 DESC;`.
2. Fix the root cause (for example, deploy a missing handler registration or restore a downstream API credential).
3. Requeue affected jobs individually through `POST /v1/dlq/{job_id}/requeue` using an API key holding the `admin:dlq` scope, which runs `REQUEUE_DEAD_LETTER_SQL`, resets `attempt` to `0`, and clears the local cache entry.

## Stuck or Expired Leases

If a worker pod dies with `SIGKILL` or exceeds its lease duration, jobs remain in `status = 'leased'` until `lease_expires_at < NOW()`. Symptoms include `expired_leases_high` in `GET /health/ready`.

1. Verify worker heartbeat intervals remain strictly shorter than `TASKFLOW_LEASE_TTL_SECONDS` (default 15s vs 90s).
2. Trigger or wait for `TaskWorker.reclaim_stale_leases()`, which executes `REQUEUE_EXPIRED_LEASES_SQL` to return expired leases to `retrying` immediately.
3. If the same job keeps expiring leases, inspect handler latency against `handler_timeout_seconds` (60s) and `TASKFLOW_LEASE_TTL_SECONDS`.

## Webhook Circuit Breaker Trips

When a tenant endpoint fails `CIRCUIT_BREAKER_THRESHOLD` (5) consecutive deliveries, `WebhookCircuitBreaker` transitions to `open` and raises `CircuitOpenError` for `CIRCUIT_BREAKER_RESET_SECONDS` (30 seconds) before allowing a single `half_open` probe.

1. Query `webhook_deliveries` filtered by `event_type` and `http_status` to distinguish `4xx` configuration errors from `5xx` outages.
2. Confirm with the tenant that their receiver endpoint responds with `2xx` and validates `v1=` HMAC signatures within the 300-second clock skew window.
3. Once healthy, allow the half-open probe to succeed automatically; the circuit resets to `closed` on the first `2xx` response.

## Rate Limit Saturation (HTTP 429)

API callers receiving HTTP `429` with `error: "rate_limit_exceeded"` have drained their tenant token bucket (`SlidingTokenBucketLimiter`). Responses include `Retry-After` indicating when the next request will refill. Check whether the client is retrying synchronously in a tight loop before raising `TASKFLOW_RATE_LIMIT_RPM` or `TASKFLOW_RATE_LIMIT_BURST_MULTIPLIER`.

## Readiness Probe Failures

`GET /health/live` only verifies the Python process is responsive. `GET /health/ready` checks PostgreSQL within `LIVENESS_TIMEOUT_SECONDS` (2.0s):

- HTTP `503` (`unhealthy`) means PostgreSQL is unreachable; investigate connection pool exhaustion or database failover.
- HTTP `200` (`degraded`) means the DB is reachable but `queue_depth > 5000` (`MAX_HEALTHY_QUEUE_DEPTH`) or `expired_leases > 25` (`MAX_HEALTHY_EXPIRED_LEASES`); scale workers or clear stuck jobs.
