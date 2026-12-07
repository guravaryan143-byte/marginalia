from __future__ import annotations

from html import escape

from app.llm.base import ChatMessage
from app.models.schemas import RetrievedChunk


def select_for_context(chunks: list[RetrievedChunk], max_chars: int) -> list[RetrievedChunk]:
    """Keep chunks in rank order until the character budget is spent (always keep the first)."""
    selected: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        if selected and used + len(chunk.text) > max_chars:
            break
        selected.append(chunk)
        used += len(chunk.text)
    return selected


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number the excerpts 1..n. Document text is escaped so it cannot close the <source> tags."""
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        page = f' page="{chunk.page}"' if chunk.page is not None else ""
        parts.append(
            f'<source id="{number}" document="{escape(chunk.filename, quote=True)}"{page}>\n'
            f"{escape(chunk.text, quote=False)}\n</source>"
        )
    return "<sources>\n" + "\n".join(parts) + "\n</sources>"


def normalise_history(history: list[ChatMessage]) -> list[ChatMessage]:
    """Providers need roles that alternate and start with a user turn; repair gaps from failed turns."""
    merged: list[ChatMessage] = []
    for message in history:
        if not message.content.strip():
            continue
        if merged and merged[-1].role == message.role:
            merged[-1] = ChatMessage(message.role, merged[-1].content + "\n\n" + message.content)
        else:
            merged.append(message)
    while merged and merged[0].role != "user":
        merged.pop(0)
    return merged


def build_messages(history: list[ChatMessage], question: str, context: str) -> list[ChatMessage]:
    final = ChatMessage("user", f"{context}\n\nQuestion: {question}")
    return normalise_history([*history, final])
