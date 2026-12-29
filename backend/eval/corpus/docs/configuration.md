# Configuration Reference

TaskFlow loads configuration once at startup through `load_settings()` in `src/taskflow/config.py`. All numeric and cross-field constraints are validated immediately so misconfigured services fail fast with `ConfigValidationError` instead of malfunctioning under load.

## Environment Variables

| Variable | Default | Constraint | Purpose |
| --- | --- | --- | --- |
| `TASKFLOW_DATABASE_URL` | *(required)* | non-empty | PostgreSQL DSN used by API and worker pools. |
| `TASKFLOW_SIGNING_SECRET` | *(required)* | length >= 16 | HMAC-SHA256 secret for `X-TaskFlow-Signature`. |
| `TASKFLOW_API_KEY_PEPPER` | *(required)* | length >= 16 | Server pepper for hashing `api_keys.key_hash`. |
| `TASKFLOW_LEASE_TTL_SECONDS` | `90` | >= 10 | Lease duration before a job is considered stale. |
| `TASKFLOW_HEARTBEAT_INTERVAL_SECONDS` | `15` | < lease TTL | Interval between worker lease heartbeats. |
| `TASKFLOW_WORKER_BATCH_SIZE` | `16` | 1..100 | Maximum jobs claimed per `CLAIM_JOBS_SQL` call. |
| `TASKFLOW_MAX_PAYLOAD_BYTES` | `262144` | > 0 | Canonical JSON payload byte ceiling (256 KiB). |
| `TASKFLOW_MAX_ATTEMPTS` | `5` | >= 1 | Default maximum attempts before dead-lettering. |
| `TASKFLOW_RATE_LIMIT_RPM` | `120` | > 0 | Sustained per-tenant token refill rate per minute. |
| `TASKFLOW_RATE_LIMIT_BURST_MULTIPLIER` | `2.0` | >= 1.0 | Burst capacity multiplier over `rate_limit_rpm`. |
| `TASKFLOW_JOB_CACHE_TTL_SECONDS` | `300` | > 0 | Base TTL for `JobStatusCache` status entries. |
| `TASKFLOW_WEBHOOK_TIMEOUT_SECONDS` | `10.0` | > 0 | HTTP timeout for each outbound webhook POST. |
| `TASKFLOW_WEBHOOK_MAX_SKEW_SECONDS` | `300` | > 0 | Allowed timestamp clock skew for replay checks. |
| `TASKFLOW_IDEMPOTENCY_TTL_SECONDS` | `86400` | > 0 | Reference window for deduplication retention (24h). |
| `TASKFLOW_CB_THRESHOLD` | `5` | >= 1 | Consecutive webhook failures to trip open. |
| `TASKFLOW_CB_RESET_SECONDS` | `30` | >= 1 | Cooldown seconds before half-open webhook probe. |
| `TASKFLOW_DLQ_RETENTION_DAYS` | `30` | >= 1 | Days before `dead_letter_entries.purge_after`. |

## Cross-Field Validation Rules

`validate_settings()` enforces invariants that prevent silent runtime failures:

- `worker_heartbeat_interval_seconds` must be strictly less than `lease_ttl_seconds`, ensuring active workers renew leases before expiry.
- `lease_ttl_seconds` cannot be below `10` seconds to avoid thrashing under brief GC pauses.
- `worker_batch_size` is capped at `100` so a single worker cannot monopolize queue capacity or hold long `FOR UPDATE` row locks.

## Tuning Guidance

For **latency-sensitive deployments**, keep `TASKFLOW_WORKER_BATCH_SIZE` small (4 to 8), lower `TASKFLOW_JOB_CACHE_TTL_SECONDS` to 60 seconds, and keep `TASKFLOW_WEBHOOK_TIMEOUT_SECONDS` tight (5.0s) so slow endpoints do not tie up worker coroutines.

For **high-throughput batch workloads**, raise `TASKFLOW_WORKER_BATCH_SIZE` to 32–64, increase `TASKFLOW_LEASE_TTL_SECONDS` to 180s (with a 30s heartbeat), and use the `bulk` queue so `critical` jobs remain unaffected.
