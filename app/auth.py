"""Team-scoped API key authentication dependencies."""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.core.security import TeamAPIKeyService

bearer_scheme = HTTPBearer(
    scheme_name="BearerAuth",
    description="Team API key via `Authorization: Bearer <api_key>`",
    auto_error=False,
)
api_key_header_scheme = APIKeyHeader(
    name="X-API-Key",
    scheme_name="ApiKeyAuth",
    description="Team API key via `X-API-Key: <api_key>`",
    auto_error=False,
)


class TeamContext(BaseModel):
    """Authenticated tenant context resolved from an API key."""

    team_id: str
    authenticated: bool = True


def _get_request_settings(request: Request) -> Settings:
    app = getattr(request, "app", None)
    state = getattr(app, "state", None)
    settings = getattr(state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


def _extract_token(request: Request) -> tuple[str | None, bool]:
    """Return ``(token, header_present)`` from Authorization or X-API-Key."""
    auth_header = request.headers.get("Authorization")
    if auth_header is not None and auth_header.strip():
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), True
        return None, True

    x_api_key = request.headers.get("X-API-Key")
    if x_api_key is not None and x_api_key.strip():
        return x_api_key.strip(), True

    return None, False


def _lookup_team(token: str, api_keys: dict[str, str]) -> str | None:
    """Perform constant-time key lookup against configured API keys."""
    matched_team: str | None = None
    token_bytes = token.encode("utf-8")
    for configured_key, team_id in api_keys.items():
        if hmac.compare_digest(token_bytes, configured_key.encode("utf-8")):
            matched_team = team_id
    return matched_team


def _lookup_team_with_db(request: Request, token: str, settings: Settings) -> str | None:
    api_keys = settings.parse_api_keys()
    if api_keys:
        matched = _lookup_team(token, api_keys)
        if matched is not None:
            return matched

    app = getattr(request, "app", None)
    state = getattr(app, "state", None)
    db = getattr(state, "db", None)
    if db is not None:
        return TeamAPIKeyService(db).verify_key(token)
    return None


def require_team_auth(
    request: Request,
    _bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    _api_key: str | None = Security(api_key_header_scheme),
) -> TeamContext:
    """Require a valid team API key via Authorization Bearer or X-API-Key."""
    token, header_present = _extract_token(request)
    if not header_present:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = _get_request_settings(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or unconfigured API key",
        )

    team_id = _lookup_team_with_db(request, token, settings)
    if team_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )

    return TeamContext(team_id=team_id, authenticated=True)


def optional_team_auth(
    request: Request,
    _bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    _api_key: str | None = Security(api_key_header_scheme),
) -> TeamContext:
    """Validate API key if supplied; otherwise enforce require_auth_for_chat or use default team."""
    settings = _get_request_settings(request)
    token, header_present = _extract_token(request)

    if header_present:
        if not token:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or unconfigured API key",
            )
        team_id = _lookup_team_with_db(request, token, settings)
        if team_id is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid API key",
            )
        return TeamContext(team_id=team_id, authenticated=True)

    if settings.require_auth_for_chat:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return TeamContext(team_id=settings.default_team_id, authenticated=False)
