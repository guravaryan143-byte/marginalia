from __future__ import annotations

from pydantic import BaseModel


class LiveOut(BaseModel):
    status: str
    version: str


class ReadyOut(BaseModel):
    status: str
    checks: dict[str, str]


class SystemInfo(BaseModel):
    """Non-secret runtime configuration for the Settings page. Never contains key values."""

    app_name: str
    version: str
    auth_required: bool
    llm_provider: str
    llm_model: str
    llm_streaming: bool
    llm_max_tokens: int
    llm_api_key_configured: bool
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    embedding_api_key_status: str  # configured | missing | not_needed
    database: str
    database_url: str  # password hidden
    max_upload_size_mb: int
    chunk_size: int
    chunk_overlap: int
    rerank: str
    top_k: int
    similarity_threshold: float
    runtime_problems: list[str]
    embedding_problem: str | None = None
