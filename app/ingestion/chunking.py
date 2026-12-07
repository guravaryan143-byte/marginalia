"""Chunking. ``Chunker`` is the seam: swap the implementation without touching ingestion."""

from __future__ import annotations

from typing import Protocol

from app.models.schemas import Chunk, ExtractedDocument

_SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


class Chunker(Protocol):
    def chunk(self, document: ExtractedDocument) -> list[Chunk]: ...


class RecursiveChunker:
    """Splits on paragraph, line, sentence then word boundaries; chunks never cross pages."""

    def __init__(self, chunk_size: int, chunk_overlap: int):
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.size = chunk_size
        self.overlap = chunk_overlap

    def chunk(self, document: ExtractedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in document.pages:
            for text in self._split(page.text, _SEPARATORS):
                text = text.strip()
                if text:
                    chunks.append(Chunk(index=len(chunks), text=text, page_number=page.page_number))
        return chunks

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.size:
            return [text]
        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                rest = separators[i + 1:]
                break
        pieces = [p for p in (text.split(sep) if sep else list(text)) if p]
        out: list[str] = []
        small: list[str] = []
        for piece in pieces:
            if len(piece) <= self.size:
                small.append(piece)
                continue
            if small:
                out.extend(self._merge(small, sep))
                small = []
            out.extend(self._split(piece, rest))
        if small:
            out.extend(self._merge(small, sep))
        return out

    def _merge(self, pieces: list[str], sep: str) -> list[str]:
        def joined_len(parts: list[str]) -> int:
            return sum(map(len, parts)) + len(sep) * max(len(parts) - 1, 0)

        chunks: list[str] = []
        current: list[str] = []
        for piece in pieces:
            if current and joined_len(current) + len(sep) + len(piece) > self.size:
                chunks.append(sep.join(current))
                while current and (
                    joined_len(current) > self.overlap
                    or joined_len(current) + len(sep) + len(piece) > self.size
                ):
                    current.pop(0)
            current.append(piece)
        if current:
            chunks.append(sep.join(current))
        return chunks
