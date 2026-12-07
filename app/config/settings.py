"""Centralised configuration. All environment variables are read here and nowhere else."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.errors import ConfigurationError

PLACEHOLDER_VALUES = frozenset({"replace-with-your-key", "replace-with-password"})
_OPTIONAL_FIELDS = (
    "llm_api_key",
    "llm_base_url",
    "embedding_api_key",
    "embedding_base_url",
    "app_password",
    "llm_temperature",
    "jwt_secret_key",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_name: str = "Marginalia"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    app_password: SecretStr | None = None

    # --- HTTP API (FastAPI backend) and the Streamlit client that talks to it ---
    api_base_url: str = "http://127.0.0.1:8100"
    api_timeout_seconds: float = 30.0          # normal requests from the Streamlit client
    api_stream_timeout_seconds: float = 120.0  # chat streaming: max silence between two events
    api_upload_timeout_seconds: float = 300.0  # uploads are indexed before the response is sent
    api_docs_enabled: bool = True              # serve /docs and /redoc; turn off in production if preferred
    cors_origins: str = "http://localhost:8501"  # comma-separated explicit allowlist ("*" is rejected)
    jwt_secret_key: SecretStr | None = None
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = 30
    rate_limit_per_minute: int = 120           # per client IP, all /api/v1 routes (0 disables)
    login_rate_limit_per_minute: int = 10      # per client IP, POST /auth/login
    chat_rate_limit_per_minute: int = 30       # per client IP, chat endpoints
    upload_rate_limit_per_minute: int = 20     # per client IP, POST /documents

    database_url: str = "sqlite:///./data/app.db"
    auto_migrate: bool = True
    upload_dir: Path = Path("./data/uploads")
    max_upload_size_mb: int = 25
    max_pdf_pages: int = 500

    llm_provider: Literal["openai", "anthropic"] = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_temperature: float | None = 0.2
    llm_max_tokens: int = 1024
    llm_streaming: bool = True
    llm_timeout_seconds: float = 60.0

    embedding_provider: Literal["openai", "fastembed"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: SecretStr | None = None
    embedding_base_url: str | None = None
    embedding_dim: int = 1536
    embedding_batch_size: int = 64

    chunk_size: int = 1000
    chunk_overlap: int = 150

    top_k: int = 5
    similarity_threshold: float = 0.25
    rerank: Literal["none", "mmr"] = "mmr"
    mmr_lambda: float = 0.7
    max_context_chars: int = 12000
    history_messages: int = 6
    condense_followups: bool = True

    @field_validator(*_OPTIONAL_FIELDS, mode="before")
    @classmethod
    def _blank_is_none(cls, value):
        # A blank value, or the placeholder shipped in .env.example, means "not configured".
        if isinstance(value, str) and (not value.strip() or value.strip() in PLACEHOLDER_VALUES):
            return None
        return value

    @field_validator("database_url")
    @classmethod
    def _normalise_database_url(cls, value: str) -> str:
        value = value.strip()
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix):]
        if not (value.startswith("sqlite") or value.startswith("postgresql+psycopg://")):
            raise ValueError("must start with sqlite:/// or postgresql://")
        return value

    @field_validator("upload_dir")
    @classmethod
    def _absolute_upload_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator(
        "max_upload_size_mb", "max_pdf_pages", "llm_max_tokens", "embedding_dim",
        "embedding_batch_size", "top_k", "max_context_chars",
    )
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be at least 1")
        return value

    @field_validator("api_base_url")
    @classmethod
    def _api_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")) or len(value) < 9:
            raise ValueError("must start with http:// or https://")
        return value

    @field_validator("cors_origins")
    @classmethod
    def _cors_origins(cls, value: str) -> str:
        origins = [o.strip().rstrip("/") for o in value.split(",") if o.strip()]
        for origin in origins:
            if origin == "*" or "*" in origin:
                raise ValueError("wildcard origins are not allowed; list each origin explicitly")
            if not origin.startswith(("http://", "https://")):
                raise ValueError(f"{origin!r} must start with http:// or https://")
        return ",".join(origins)

    @field_validator("access_token_expire_minutes")
    @classmethod
    def _token_minutes(cls, value: int) -> int:
        if not 1 <= value <= 24 * 60:
            raise ValueError("must be between 1 and 1440")
        return value

    @field_validator("api_timeout_seconds", "api_stream_timeout_seconds", "api_upload_timeout_seconds")
    @classmethod
    def _positive_seconds(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value

    @field_validator(
        "rate_limit_per_minute", "login_rate_limit_per_minute",
        "chat_rate_limit_per_minute", "upload_rate_limit_per_minute", "history_messages",
    )
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must not be negative")
        return value

    @field_validator("chunk_size")
    @classmethod
    def _chunk_size_range(cls, value: int) -> int:
        if not 100 <= value <= 8000:
            raise ValueError("must be between 100 and 8000")
        return value

    @field_validator("similarity_threshold", "mmr_lambda")
    @classmethod
    def _unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("must be between 0 and 1")
        return value

    @field_validator("llm_temperature")
    @classmethod
    def _temperature_range(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 2.0:
            raise ValueError("must be between 0 and 2")
        return value

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [o for o in self.cors_origins.split(",") if o]

    @property
    def auth_required(self) -> bool:
        return self.app_password is not None

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def effective_embedding_api_key(self) -> SecretStr | None:
        if self.embedding_api_key:
            return self.embedding_api_key
        if self.llm_provider == "openai":
            return self.llm_api_key
        return None

    def secret_values(self) -> list[str]:
        """Every secret value, so the logger can redact them."""
        secrets = [self.llm_api_key, self.embedding_api_key, self.app_password, self.jwt_secret_key]
        values = [s.get_secret_value() for s in secrets if s and s.get_secret_value()]
        from sqlalchemy.engine import make_url

        try:
            password = make_url(self.database_url).password
        except Exception:
            password = None
        if password:
            values.append(password)
        return values

    def llm_problem(self) -> str | None:
        return None if self.llm_api_key else "AI service is not configured: set LLM_API_KEY."

    def embedding_problem(self) -> str | None:
        if self.embedding_provider == "openai" and not self.effective_embedding_api_key:
            return "Embedding service is not configured: set EMBEDDING_API_KEY."
        return None

    def runtime_problems(self) -> list[str]:
        """Problems that stop questions or uploads from working, in user-readable form."""
        return [p for p in (self.llm_problem(), self.embedding_problem()) if p]


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']).upper()}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigurationError(
            f"Invalid configuration: {details}",
            user_message=f"Invalid configuration — {details}",
        ) from None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
