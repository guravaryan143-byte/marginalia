"""Start-up validation for the API. Settings themselves live in ``app.config`` (single source)."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import ConfigurationError

# RFC 7518 section 3.2: the HMAC key should be at least as long as the hash output.
MIN_JWT_SECRET_LENGTH = {"HS256": 32, "HS384": 48, "HS512": 64}


def validate_startup(settings: Settings) -> list[str]:
    """Raise ConfigurationError for settings that make the API unsafe or unusable.

    Returns non-fatal warnings (logged once at start-up).
    """
    warnings: list[str] = []
    if settings.auth_required:
        secret = settings.jwt_secret_key.get_secret_value() if settings.jwt_secret_key else ""
        minimum = MIN_JWT_SECRET_LENGTH[settings.jwt_algorithm]
        if len(secret) < minimum:
            raise ConfigurationError(
                "JWT_SECRET_KEY missing or too short",
                user_message=(
                    f"APP_PASSWORD is set, so JWT_SECRET_KEY is required (at least {minimum} "
                    f"characters for {settings.jwt_algorithm}). Generate one with: "
                    'python -c "import secrets; print(secrets.token_urlsafe(48))"'
                ),
            )
    else:
        warnings.append(
            "APP_PASSWORD is not set: the API is open to anyone who can reach it. "
            "Bind to 127.0.0.1 or set APP_PASSWORD and JWT_SECRET_KEY before exposing it."
        )
    if not settings.cors_origin_list:
        warnings.append("CORS_ORIGINS is empty: browsers on other origins cannot call this API.")
    if settings.is_postgres and settings.auto_migrate:
        warnings.append(
            "AUTO_MIGRATE=true on PostgreSQL: the schema is upgraded automatically at start-up. "
            "For production set AUTO_MIGRATE=false and run `python -m app.database.migrate` as a deploy step."
        )
    return warnings
