"""API key extraction, HMAC-SHA256 verification, and scope enforcement."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import hmac
import time

from taskflow.config import AUTH_HEADER_NAME, KEY_ID_PREFIX

VALID_SCOPES: frozenset[str] = frozenset({"jobs:read", "jobs:write", "admin:dlq"})


class AuthenticationError(PermissionError):
    """Domain error raised when an API key is missing, invalid, expired, or unscoped."""

    def __init__(self, code: str, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ApiKeyRecord:
    """Stored metadata for a tenant API key; raw secrets are never persisted."""

    key_id: str
    tenant_id: str
    key_hash: str
    scopes: frozenset[str]
    expires_at: float | None = None
    revoked: bool = False


def compute_api_key_hash(raw_key: str, pepper: str) -> str:
    """Compute a keyed HMAC-SHA256 digest of a raw TaskFlow API key."""
    if not raw_key or not pepper:
        raise ValueError("raw_key and pepper must be non-empty strings")
    return hmac.new(
        pepper.encode("utf-8"),
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def extract_bearer_or_header_key(headers: Mapping[str, str]) -> str:
    """Extract an API key from X-TaskFlow-Key or Authorization Bearer header."""
    normalized = {key.lower(): value.strip() for key, value in headers.items()}
    direct_key = normalized.get(AUTH_HEADER_NAME.lower(), "")
    if direct_key:
        return direct_key

    auth_header = normalized.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token

    raise AuthenticationError(
        code="missing_key",
        message=f"Provide an API key via {AUTH_HEADER_NAME} or Authorization Bearer header",
        status_code=401,
    )


def verify_api_key_token(
    raw_key: str,
    record: ApiKeyRecord | None,
    *,
    pepper: str,
    required_scope: str,
    now: float | None = None,
) -> ApiKeyRecord:
    """Verify key format, revocation state, HMAC digest, expiration, and scope."""
    if required_scope not in VALID_SCOPES:
        raise ValueError(f"Unknown scope requested: {required_scope!r}")

    if not raw_key.startswith(KEY_ID_PREFIX):
        raise AuthenticationError(
            code="invalid_prefix",
            message=f"API keys must start with {KEY_ID_PREFIX!r}",
            status_code=401,
        )

    if record is None or record.revoked:
        raise AuthenticationError(
            code="invalid_key",
            message="API key is unrecognized or has been revoked",
            status_code=401,
        )

    current_ts = time.time() if now is None else now
    if record.expires_at is not None and current_ts >= record.expires_at:
        raise AuthenticationError(
            code="expired_key",
            message=f"API key {record.key_id} expired",
            status_code=401,
        )

    expected_hash = compute_api_key_hash(raw_key, pepper)
    if not hmac.compare_digest(expected_hash, record.key_hash):
        raise AuthenticationError(
            code="invalid_key",
            message="API key signature check failed",
            status_code=401,
        )

    if required_scope not in record.scopes:
        raise AuthenticationError(
            code="insufficient_scope",
            message=f"API key {record.key_id} lacks required scope {required_scope!r}",
            status_code=403,
        )

    return record
