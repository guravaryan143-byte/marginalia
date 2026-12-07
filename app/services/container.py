"""Wires settings, database, providers and services together. The UI only talks to this."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property

from app.config import Settings
from app.core.errors import DatabaseUnavailableError
from app.database.engine import check_connection, create_db_engine, make_session_factory
from app.database.migrate import current_revision, head_revision, upgrade_to_head
from app.embeddings.base import Embedder
from app.embeddings.factory import create_embedder
from app.ingestion.chunking import RecursiveChunker
from app.llm.base import LLMService
from app.llm.factory import create_llm
from app.rag.pipeline import RagPipeline
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import create_vector_store
from app.services.conversations import ConversationService
from app.services.documents import DocumentService

log = logging.getLogger(__name__)


class Providers:
    """Lazily built external clients, so a missing API key never crashes start-up.

    ``cached_property`` does not cache a raised error, so fixing the key and retrying works.
    """

    def __init__(self, settings: Settings):
        self._settings = settings

    @cached_property
    def embedder(self) -> Embedder:
        return create_embedder(self._settings)

    @cached_property
    def llm(self) -> LLMService:
        return create_llm(self._settings)


@dataclass
class Container:
    settings: Settings
    providers: object
    documents: DocumentService
    conversations: ConversationService
    retriever: Retriever
    rag: RagPipeline
    session_factory: object


def build_container(settings: Settings, providers=None) -> Container:
    engine = create_db_engine(settings)
    check_connection(engine)
    if settings.auto_migrate:
        upgrade_to_head(settings)
    elif current_revision(engine) != head_revision(settings):
        raise DatabaseUnavailableError(
            "Schema out of date",
            user_message="The database schema is out of date. Run `python -m app.database.migrate`.",
        )
    session_factory = make_session_factory(engine)
    providers = providers or Providers(settings)
    store = create_vector_store(engine)
    chunker = RecursiveChunker(settings.chunk_size, settings.chunk_overlap)
    retriever = Retriever(settings, providers, store, session_factory)
    return Container(
        settings=settings,
        providers=providers,
        documents=DocumentService(settings, providers, session_factory, store, chunker),
        conversations=ConversationService(session_factory),
        retriever=retriever,
        rag=RagPipeline(settings, providers, retriever),
        session_factory=session_factory,
    )
