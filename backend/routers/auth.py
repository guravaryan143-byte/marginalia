from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.config import Settings
from app.core.errors import AuthenticationError, ConfigurationError
from backend.core.security import create_access_token, verify_password
from backend.dependencies import get_app_settings, rate_limited
from backend.schemas.auth import AuthStatus, LoginRequest, TokenResponse

log = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/status", response_model=AuthStatus, summary="Is a password required?")
def status(settings: Settings = Depends(get_app_settings)) -> AuthStatus:
    return AuthStatus(auth_required=settings.auth_required)


@router.post(
    "/login", response_model=TokenResponse, dependencies=[Depends(rate_limited("login"))],
    summary="Exchange the workspace password for a short-lived bearer token",
)
def login(body: LoginRequest, settings: Settings = Depends(get_app_settings)) -> TokenResponse:
    if not settings.auth_required:
        raise ConfigurationError(
            "Login attempted but APP_PASSWORD is unset", user_message="This workspace has no password set."
        )
    if not verify_password(settings, body.password):
        log.warning("Failed login attempt")
        raise AuthenticationError("Wrong password", user_message="That password is not correct.")
    token, expires_in = create_access_token(settings)
    return TokenResponse(access_token=token, expires_in=expires_in)
