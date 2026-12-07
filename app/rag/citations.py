from __future__ import annotations

import re
from dataclasses import dataclass

from app.models.schemas import RetrievedChunk, SourceRef

# [1], [1, 2], [1;2]. Not preceded by a word character, so code like arr[1] is left alone.
_MARKER = re.compile(r"(?<!\w)\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]")


@dataclass(frozen=True)
class CitationResult:
    text: str
    cited: list[int]
    invalid: list[int]


def resolve_citations(text: str, source_count: int) -> CitationResult:
    """Keep markers that point at real sources; drop any the model made up."""
    cited: set[int] = set()
    invalid: set[int] = set()

    def replace(match: re.Match) -> str:
        numbers = [int(n) for n in re.split(r"\s*[,;]\s*", match.group(1))]
        valid = [n for n in numbers if 1 <= n <= source_count]
        invalid.update(n for n in numbers if n not in valid)
        cited.update(valid)
        return f"[{', '.join(str(n) for n in dict.fromkeys(valid))}]" if valid else ""

    cleaned = _MARKER.sub(replace, text)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    return CitationResult(cleaned, sorted(cited), sorted(invalid))


def build_sources(chunks: list[RetrievedChunk], cited: list[int]) -> list[SourceRef]:
    """Sources shown to the user: exactly the chunks the model was given, numbered as in its prompt."""
    return [
        SourceRef(
            number=number,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            excerpt=chunk.text,
            score=round(chunk.score, 4),
            cited=number in cited,
        )
        for number, chunk in enumerate(chunks, start=1)
    ]
