"""Plain data objects passed between layers (no ORM, no UI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    pages: list[ExtractedPage]

    @property
    def page_count(self) -> int | None:
        numbers = [p.page_number for p in self.pages if p.page_number is not None]
        return len(numbers) or None


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page_number: int | None


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    score: float
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class SourceRef:
    """One source shown to the user; ``number`` is the [n] the model was told to cite."""

    number: int
    document_id: str
    filename: str
    page: int | None
    excerpt: str
    score: float
    cited: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetrievalOutcome:
    query: str
    standalone_query: str
    chunks: list[RetrievedChunk]
    indexed_chunks_available: bool


@dataclass
class RagAnswer:
    text: str
    sources: list[SourceRef]
    standalone_query: str
    invalid_citations: list[int] = field(default_factory=list)
