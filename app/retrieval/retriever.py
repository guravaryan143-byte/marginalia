from __future__ import annotations

import logging
from collections.abc import Sequence

from app.config import Settings
from app.core.errors import AppError, RetrievalError
from app.database.engine import session_scope
from app.models.schemas import RetrievedChunk
from app.retrieval.rerank import mmr_rerank
from app.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)
_OVERSAMPLE = 4


class Retriever:
    def __init__(self, settings: Settings, providers, vector_store: VectorStore, session_factory):
        self.settings = settings
        self._providers = providers
        self._store = vector_store
        self._session_factory = session_factory

    def has_content(self, document_ids: Sequence[str] | None = None) -> bool:
        with session_scope(self._session_factory) as session:
            return self._store.count(session, document_ids) > 0

    def retrieve(
        self,
        query: str,
        *,
        document_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self.settings.top_k
        floor = self.settings.similarity_threshold if threshold is None else threshold
        use_mmr = self.settings.rerank == "mmr"
        try:
            vector = self._providers.embedder.embed_query(query)
            with session_scope(self._session_factory) as session:
                candidates = self._store.search(
                    session,
                    vector,
                    limit=k * _OVERSAMPLE if use_mmr else k,
                    document_ids=document_ids,
                    with_embeddings=use_mmr,
                )
        except AppError:
            raise
        except Exception as exc:
            log.error("Retrieval failed: %s", exc.__class__.__name__, exc_info=True)
            raise RetrievalError(exc.__class__.__name__) from exc
        relevant = [c for c in candidates if c.score >= floor]
        if use_mmr:
            relevant = mmr_rerank(vector, relevant, k, self.settings.mmr_lambda)
        for chunk in relevant:
            chunk.embedding = None
        return relevant[:k]
