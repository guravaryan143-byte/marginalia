from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from backend.schemas.chat import SourceOut


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] | None = None


class ConversationOut(BaseModel):
    id: str
    title: str
    updated_at: datetime
    message_count: int


class MessageOut(BaseModel):
    role: str
    content: str
    sources: list[SourceOut] = []


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class ConversationList(BaseModel):
    items: list[ConversationOut]
    total: int
