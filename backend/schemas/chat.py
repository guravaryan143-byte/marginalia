from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.schemas.common import UUIDStr

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class SourceOut(BaseModel):
    model_config = ConfigDict(extra="ignore")
    number: int = 0
    document_id: str = ""
    filename: str = ""
    page: int | None = None
    excerpt: str = ""
    score: float = 0.0
    cited: bool = False


class RetrievalOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_ids: list[UUIDStr] | None = Field(default=None, max_length=50)
    top_k: int | None = Field(default=None, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatRequest(RetrievalOptions):
    message: Message
    conversation_id: UUIDStr | None = None


class AssistantMessage(BaseModel):
    role: str = "assistant"
    content: str
    sources: list[SourceOut] = []


class ChatResponse(BaseModel):
    conversation_id: str
    message: AssistantMessage
    standalone_query: str
    invalid_citations: list[int] = []
