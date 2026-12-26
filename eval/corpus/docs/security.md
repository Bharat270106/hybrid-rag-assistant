# Security Model

TaskFlow enforces defense in depth across API authentication, authorization scopes, tenant boundaries, webhook signing, and payload limits.

## API Key Authentication

Clients authenticate every `/v1/*` request with a raw key carrying the `tf_live_` prefix (`KEY_ID_PREFIX`). Keys are accepted either in the `X-TaskFlow-Key` header (`AUTH_HEADER_NAME`) or as an `Authorization: Bearer <token>` header via `extract_bearer_or_header_key`.

Raw API keys are never stored in PostgreSQL. Instead, `api_keys.key_hash` stores a keyed HMAC-SHA256 digest computed with `TASKFLOW_API_KEY_PEPPER`. Verification in `verify_api_key_token` checks prefix format, revocation status, expiration timestamp, and compares digests using constant-time `hmac.compare_digest` to prevent timing side-channel leaks.

## Authorization Scopes

Every API key carries a minimal set of scopes from `VALID_SCOPES`:

- `jobs:read` — Required for `GET /v1/jobs/{job_id}`.
- `jobs:write` — Required for `POST /v1/jobs`.
- `admin:dlq` — Required for `POST /v1/dlq/{job_id}/requeue`.

Missing, revoked, malformed, or expired keys return HTTP `401`. Valid keys lacking the endpoint's required scope return HTTP `403` with error code `insufficient_scope`.

## Webhook Signing and Replay Protection

Outbound webhook requests sign the exact string `{timestamp}.{raw_body}` with `TASKFLOW_SIGNING_SECRET` using HMAC-SHA256 and emit the digest in `X-TaskFlow-Signature` prefixed by `v1=`. The Unix epoch seconds timestamp travels in `X-TaskFlow-Timestamp`.

Receivers validating deliveries with `verify_webhook_signature` reject timestamps drifting further than `WEBHOOK_MAX_SKEW_SECONDS` (default 300 seconds) from wall-clock time before checking the digest in constant time. Rejecting stale timestamps prevents captured requests from being replayed hours later even if TLS traffic were logged at a proxy.

## Secret Rotation and Startup Guardrails

Both `TASKFLOW_SIGNING_SECRET` and `TASKFLOW_API_KEY_PEPPER` must be at least 16 characters; `load_settings` fails fast with `ConfigValidationError` otherwise. During secret rotation, publish the new webhook secret alongside the old one on the receiver side before flipping `TASKFLOW_SIGNING_SECRET` on TaskFlow workers.

## Tenant Isolation and Payload Guardrails

All database lookups (`FETCH_JOB_BY_ID_SQL`, `REQUEUE_DEAD_LETTER_SQL`) and cache keys (`tf:job:{tenant_id}:{job_id}`) require `tenant_id` derived exclusively from the verified `ApiKeyRecord`, never from request body fields. Payloads are bounded to `MAX_PAYLOAD_BYTES` (262,144 bytes) in canonical JSON UTF-8 encoding to limit memory spikes and database bloat from oversized requests.
