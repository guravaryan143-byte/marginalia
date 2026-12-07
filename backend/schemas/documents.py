from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: str
    error_message: str | None = None
    page_count: int | None = None
    chunk_count: int = 0
    created_at: datetime


class DocumentUploadOut(DocumentOut):
    duplicate: bool = False


class DocumentList(BaseModel):
    items: list[DocumentOut]
    total: int
