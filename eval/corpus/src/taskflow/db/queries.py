"""Parameterized PostgreSQL queries for TaskFlow queue, lease, and DLQ state."""

INSERT_JOB_IDEMPOTENT_SQL = """
WITH inserted AS (
    INSERT INTO jobs (
        id, tenant_id, queue_name, job_type, payload,
        idempotency_key, priority, max_attempts
    )
    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
    ON CONFLICT (tenant_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL
        DO NOTHING
    RETURNING id, tenant_id, queue_name, job_type, payload, status,
              priority, attempt, max_attempts, idempotency_key, lease_token
)
SELECT * FROM inserted
UNION ALL
SELECT id, tenant_id, queue_name, job_type, payload, status,
       priority, attempt, max_attempts, idempotency_key, lease_token
FROM jobs
WHERE tenant_id = %s
  AND idempotency_key = %s
  AND NOT EXISTS (SELECT 1 FROM inserted)
LIMIT 1;
"""

CLAIM_JOBS_SQL = """
WITH candidates AS (
    SELECT id
    FROM jobs
    WHERE queue_name = ANY(%s)
      AND status IN ('pending', 'retrying')
      AND available_at <= NOW()
    ORDER BY array_position(%s::text[], queue_name) ASC,
             priority DESC,
             available_at ASC,
             created_at ASC
    LIMIT %s
    FOR UPDATE SKIP LOCKED
)
UPDATE jobs AS j
SET status = 'leased',
    lease_token = gen_random_uuid(),
    lease_expires_at = NOW() + make_interval(secs => %s),
    attempt = j.attempt + 1,
    updated_at = NOW()
FROM candidates
WHERE j.id = candidates.id
RETURNING j.id, j.tenant_id, j.queue_name, j.job_type, j.payload, j.status,
          j.priority, j.attempt, j.max_attempts, j.idempotency_key, j.lease_token;
"""

COMPLETE_JOB_SQL = """
UPDATE jobs
SET status = 'succeeded',
    lease_token = NULL,
    lease_expires_at = NULL,
    last_error = NULL,
    updated_at = NOW()
WHERE id = %s
  AND lease_token = %s
  AND status = 'leased'
RETURNING id;
"""

SCHEDULE_RETRY_SQL = """
UPDATE jobs
SET status = 'retrying',
    available_at = NOW() + make_interval(secs => %s),
    lease_token = NULL,
    lease_expires_at = NULL,
    last_error = %s,
    updated_at = NOW()
WHERE id = %s
  AND lease_token = %s
  AND status = 'leased'
RETURNING id;
"""

MOVE_TO_DEAD_LETTER_SQL = """
WITH transitioned AS (
    UPDATE jobs
    SET status = 'dead_letter',
        lease_token = NULL,
        lease_expires_at = NULL,
        last_error = %s,
        updated_at = NOW()
    WHERE id = %s
      AND lease_token = %s
      AND status = 'leased'
    RETURNING id, tenant_id, attempt
)
INSERT INTO dead_letter_entries (job_id, tenant_id, reason, failed_attempts, purge_after)
SELECT id, tenant_id, %s, attempt, NOW() + make_interval(days => %s)
FROM transitioned
ON CONFLICT (job_id) DO UPDATE
    SET reason = EXCLUDED.reason,
        failed_attempts = EXCLUDED.failed_attempts,
        dead_lettered_at = NOW(),
        purge_after = EXCLUDED.purge_after
RETURNING job_id;
"""

REQUEUE_EXPIRED_LEASES_SQL = """
UPDATE jobs
SET status = 'retrying',
    available_at = NOW(),
    lease_token = NULL,
    lease_expires_at = NULL,
    last_error = COALESCE(last_error, 'lease_expired'),
    updated_at = NOW()
WHERE status = 'leased'
  AND lease_expires_at < NOW()
RETURNING id;
"""

REQUEUE_DEAD_LETTER_SQL = """
WITH deleted AS (
    DELETE FROM dead_letter_entries
    WHERE tenant_id = %s
      AND job_id = %s
    RETURNING job_id
)
UPDATE jobs
SET status = 'pending',
    attempt = 0,
    available_at = NOW(),
    last_error = NULL,
    updated_at = NOW()
WHERE id IN (SELECT job_id FROM deleted)
RETURNING id;
"""

GET_QUEUE_DEPTH_SQL = """
SELECT queue_name, status, COUNT(*)::integer AS job_count
FROM jobs
WHERE status IN ('pending', 'retrying', 'leased')
GROUP BY queue_name, status
ORDER BY queue_name, status;
"""

FETCH_JOB_BY_ID_SQL = """
SELECT id, tenant_id, queue_name, job_type, payload, status,
       priority, attempt, max_attempts, last_error, available_at, updated_at
FROM jobs
WHERE tenant_id = %s
  AND id = %s;
"""
