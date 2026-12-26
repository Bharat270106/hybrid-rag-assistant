# Status Retrieval and Caching

TaskFlow exposes high-frequency job polling via `GET /v1/jobs/{job_id}`. To shield PostgreSQL from hot polling loops without introducing an external cache tier, API workers maintain a bounded in-memory `JobStatusCache`.

## Key Namespace and Tenant Isolation

Cache entries are keyed using `build_job_cache_key(tenant_id, job_id)`, which returns `tf:job:{tenant_id}:{job_id}`. Including `tenant_id` directly inside the key ensures one tenant can never observe another tenant's cached payload even if a UUID were guessed or shared.

## Expiration Jitter and Eviction

Each entry stores a monotonic expiry timestamp computed from `JOB_CACHE_TTL_SECONDS` (default 300 seconds) multiplied by a uniform random factor in `[1 - jitter_ratio, 1 + jitter_ratio]` where `jitter_ratio` defaults to `0.15`. Adding expiry jitter spreads refreshes smoothly over time so jobs created in the same batch do not expire simultaneously and trigger a synchronized database spike. When `max_entries` (4096 by default) is reached, `OrderedDict.popitem(last=False)` evicts the least recently used record and increments `evictions`.

## Stampede Protection via Singleflight

When a popular job record expires or misses cold, dozens of concurrent pollers could hit `FETCH_JOB_BY_ID_SQL` at once. `JobStatusCache.get_or_fetch` guards misses with an in-flight dictionary (`_inflight`) storing an `asyncio.Future`. Only the first caller executes the PostgreSQL loader; concurrent followers await `asyncio.shield(pending)` so a single cancelled HTTP client never aborts the shared database lookup. Once resolved, the result populates the cache and fans out to every waiter.

## Write-Through Invalidation Strategy

Rather than relying purely on TTL expiration after state transitions, TaskFlow explicitly calls `invalidate_job(tenant_id, job_id)` on every mutating boundary:

- `JobQueueService.enqueue` invalidates immediately after inserting or deduplicating a job.
- `TaskWorker.process_single_job` invalidates on `succeeded`, `retrying`, and `dead_letter` transitions.
- `JobQueueService.requeue_from_dlq` invalidates after returning a dead-lettered job to `pending`.

Note that in multi-replica API deployments, in-memory invalidation only clears the local process cache. Cross-replica staleness is bounded by `JOB_CACHE_TTL_SECONDS` and should be shortened when sub-minute polling freshness is required.

## Monitoring Cache Health

`JobStatusCache.stats()` exposes `entries`, `hits`, `misses`, `evictions`, and `hit_rate`, which are embedded in `GET /health/ready`. Sustained drops in `hit_rate` combined with rising `evictions` usually indicate `max_entries` is too small for the active polling working set.
