"""Settings for the Streamlit process only.

The UI talks to the FastAPI backend and never touches the database or the AI providers, so it must not
load their credentials: this class reads just the few variables the UI needs and ignores the rest of .env.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.errors import ConfigurationError


class FrontendSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False)

    app_name: str = "Marginalia"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_base_url: str = "http://127.0.0.1:8100"
    api_timeout_seconds: float = 30.0
    api_stream_timeout_seconds: float = 120.0
    api_upload_timeout_seconds: float = 300.0

    @field_validator("api_base_url")
    @classmethod
    def _base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")) or len(value) < 9:
            raise ValueError("must start with http:// or https://")
        return value

    @field_validator("api_timeout_seconds", "api_stream_timeout_seconds", "api_upload_timeout_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value


def load_frontend_settings() -> FrontendSettings:
    try:
        return FrontendSettings()
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(str(p) for p in e['loc']).upper()}: {e['msg']}" for e in exc.errors())
        raise ConfigurationError(f"Invalid configuration: {details}", user_message=f"Invalid configuration — {details}") from None


@lru_cache(maxsize=1)
def get_frontend_settings() -> FrontendSettings:
    return load_frontend_settings()
