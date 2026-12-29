"""API security dependencies for mutating and administrative endpoints."""

import secrets

from fastapi import HTTPException, Request, status

from app.core.config import Settings


def _extract_provided_key(request: Request) -> str | None:
    """Extract an admin API key from X-API-Key or Authorization Bearer header."""
    api_key = request.headers.get("X-API-Key")
    if api_key is not None:
        stripped = api_key.strip()
        return stripped or None

    authorization = request.headers.get("Authorization")
    if authorization:
        scheme, _, credentials = authorization.partition(" ")
        if scheme.lower() == "bearer":
            stripped = credentials.strip()
            return stripped or None

    return None


def require_admin_key(request: Request) -> None:
    """Require matching ADMIN_API_KEY when configured in application settings."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    expected_key = settings.admin_api_key if settings else None
    if not expected_key:
        return

    provided_key = _extract_provided_key(request)
    if not provided_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin API key is required for this action.",
        )

    if not secrets.compare_digest(provided_key.encode("utf-8"), expected_key.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid admin API key.",
        )
