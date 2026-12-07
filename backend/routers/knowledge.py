from __future__ import annotations

from fastapi import APIRouter, Depends

from app.rag.citations import build_sources
from app.services.container import Container
from backend.dependencies import get_container, rate_limited, require_auth
from backend.schemas.chat import SourceOut
from backend.schemas.knowledge import KnowledgeSearchRequest, KnowledgeSearchResponse, KnowledgeStatsOut

router = APIRouter(prefix="/knowledge", tags=["knowledge"], dependencies=[Depends(require_auth)])


@router.get("/stats", response_model=KnowledgeStatsOut, summary="Knowledge-base statistics")
def stats(container: Container = Depends(get_container)) -> KnowledgeStatsOut:
    s = container.documents.stats()
    return KnowledgeStatsOut(documents=s.documents, indexed_documents=s.indexed_documents, chunks=s.chunks)


@router.post(
    "/search", response_model=KnowledgeSearchResponse, dependencies=[Depends(rate_limited("chat"))],
    summary="Search indexed passages directly, without calling the language model",
)
def search(body: KnowledgeSearchRequest, container: Container = Depends(get_container)) -> KnowledgeSearchResponse:
    chunks = container.retriever.retrieve(
        body.query, document_ids=body.document_ids, top_k=body.top_k, threshold=body.threshold
    )
    return KnowledgeSearchResponse(results=[SourceOut(**s.to_dict()) for s in build_sources(chunks, [])])
