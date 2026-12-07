from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import Settings
from app.core.logging import redact_database_url
from backend import __version__
from backend.dependencies import get_app_settings, require_auth
from backend.schemas.system import SystemInfo

router = APIRouter(prefix="/system", tags=["system"], dependencies=[Depends(require_auth)])


@router.get("/info", response_model=SystemInfo, summary="Non-secret runtime configuration")
def info(s: Settings = Depends(get_app_settings)) -> SystemInfo:
    if s.embedding_provider != "openai":
        embedding_key = "not_needed"
    else:
        embedding_key = "configured" if s.effective_embedding_api_key else "missing"
    return SystemInfo(
        app_name=s.app_name, version=__version__, auth_required=s.auth_required,
        llm_provider=s.llm_provider, llm_model=s.llm_model, llm_streaming=s.llm_streaming,
        llm_max_tokens=s.llm_max_tokens, llm_api_key_configured=bool(s.llm_api_key),
        embedding_provider=s.embedding_provider, embedding_model=s.embedding_model,
        embedding_dim=s.embedding_dim, embedding_api_key_status=embedding_key,
        database="postgresql" if s.is_postgres else "sqlite",
        database_url=redact_database_url(s.database_url),
        max_upload_size_mb=s.max_upload_size_mb, chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap,
        rerank=s.rerank, top_k=s.top_k, similarity_threshold=s.similarity_threshold,
        runtime_problems=s.runtime_problems(), embedding_problem=s.embedding_problem(),
    )
