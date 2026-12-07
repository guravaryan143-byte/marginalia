"""FastAPI dependencies: service container, settings, authentication and per-route rate limits."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import Engine

from app.config import Settings
from app.core.errors import AuthenticationError, DatabaseUnavailableError, RateLimitError
from app.services.container import Container
from backend.core.security import decode_access_token
from backend.middleware import client_ip

bearer_scheme = HTTPBearer(auto_error=False, description="JWT from POST /api/v1/auth/login")


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise DatabaseUnavailableError("Service container is not initialised")
    return container


def get_engine(container: Container) -> Engine:
    return container.session_factory.kw["bind"]  # type: ignore[attr-defined]


def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_app_settings),
) -> None:
    """No-op when APP_PASSWORD is unset (open workspace, as before); otherwise a valid JWT is required."""
    if not settings.auth_required:
        return
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AuthenticationError("Missing bearer token")
    decode_access_token(settings, credentials.credentials)


def rate_limited(name: str) -> Callable[[Request], None]:
    """Dependency factory: apply the named limiter (login, chat, upload) to this route."""

    def dependency(request: Request) -> None:
        limiter = request.app.state.limiters[name]
        allowed, retry_after = limiter.hit(client_ip(request.scope))
        if not allowed:
            raise RateLimitError(retry_after=retry_after)

    return dependency
