"""Question -> standalone query -> retrieval -> grounded prompt -> streamed answer -> citations."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence

from app.config import Settings
from app.core.errors import AppError
from app.core.sanitize import sanitize_markdown
from app.llm.base import ChatMessage
from app.models.schemas import RagAnswer, RetrievalOutcome
from app.rag.citations import build_sources, resolve_citations
from app.rag.context import build_context, build_messages, normalise_history, select_for_context
from app.rag.prompts import CONDENSE_PROMPT, NO_DOCUMENTS_MESSAGE, NO_RELEVANT_MESSAGE, SYSTEM_PROMPT
from app.retrieval.retriever import Retriever

log = logging.getLogger(__name__)


class RagPipeline:
    def __init__(self, settings: Settings, providers, retriever: Retriever):
        self.settings = settings
        self._providers = providers
        self._retriever = retriever

    def retrieve(
        self,
        question: str,
        history: list[ChatMessage],
        *,
        document_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> RetrievalOutcome:
        if not self._retriever.has_content(document_ids):
            return RetrievalOutcome(question, question, [], indexed_chunks_available=False)
        standalone = self._standalone_query(question, history)
        chunks = self._retriever.retrieve(
            standalone, document_ids=document_ids, top_k=top_k, threshold=threshold
        )
        chunks = select_for_context(chunks, self.settings.max_context_chars)
        return RetrievalOutcome(question, standalone, chunks, indexed_chunks_available=True)

    def stream_answer(
        self, question: str, history: list[ChatMessage], outcome: RetrievalOutcome
    ) -> Iterator[str]:
        if not outcome.indexed_chunks_available:
            yield NO_DOCUMENTS_MESSAGE
            return
        if not outcome.chunks:
            yield NO_RELEVANT_MESSAGE
            return
        messages = build_messages(
            self._recent(history), question, build_context(outcome.chunks)
        )
        yield from self._providers.llm.stream(SYSTEM_PROMPT, messages)

    def finalize(self, text: str, outcome: RetrievalOutcome) -> RagAnswer:
        """Validate citations against what was really retrieved and attach the source list."""
        if not outcome.chunks:
            return RagAnswer(
                text=sanitize_markdown(text), sources=[], standalone_query=outcome.standalone_query
            )
        result = resolve_citations(sanitize_markdown(text), len(outcome.chunks))
        return RagAnswer(
            text=result.text,
            sources=build_sources(outcome.chunks, result.cited),
            standalone_query=outcome.standalone_query,
            invalid_citations=result.invalid,
        )

    def answer(self, question: str, history: list[ChatMessage], **retrieval_options) -> RagAnswer:
        """Non-streaming convenience used by tests and scripts."""
        outcome = self.retrieve(question, history, **retrieval_options)
        text = "".join(self.stream_answer(question, history, outcome))
        return self.finalize(text, outcome)

    def _recent(self, history: list[ChatMessage]) -> list[ChatMessage]:
        limit = self.settings.history_messages
        return normalise_history(history[-limit:]) if limit else []

    def _standalone_query(self, question: str, history: list[ChatMessage]) -> str:
        recent = self._recent(history)
        if not self.settings.condense_followups or not recent:
            return question
        transcript = "\n".join(f"{m.role}: {m.content[:600]}" for m in recent)
        try:
            rewritten = self._providers.llm.generate(
                CONDENSE_PROMPT,
                [ChatMessage("user", f"{transcript}\nuser: {question}")],
            ).strip()
        except AppError:
            log.warning("Follow-up rewrite failed; using the original question")
            return question
        return rewritten[:500] or question
