from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, StringConstraints

from backend.schemas.chat import RetrievalOptions, SourceOut

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class KnowledgeSearchRequest(RetrievalOptions):
    query: Query


class KnowledgeSearchResponse(BaseModel):
    results: list[SourceOut]


class KnowledgeStatsOut(BaseModel):
    documents: int
    indexed_documents: int
    chunks: int
