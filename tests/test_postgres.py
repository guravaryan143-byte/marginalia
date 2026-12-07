"""Exercises the production backend: PostgreSQL + pgvector.

Skipped unless TEST_DATABASE_URL points at a disposable database whose role may CREATE EXTENSION vector.
    TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/rag_test python -m pytest -m postgres
"""

import os

import pytest
from sqlalchemy import create_engine, inspect, text

from app.config import Settings
from app.retrieval.vector_store import PgVectorStore
from app.services.container import build_container
from tests.fakes import FakeEmbedder, FakeLLM, Providers
from tests.pdfs import make_pdf

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [pytest.mark.postgres, pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")]

DOCS = {
    "refunds.txt": "Customers may request a refund within thirty days of purchase.",
    "shipping.txt": "Standard shipping is free for orders above fifty dollars.",
    "security.txt": "All remote work must use the company VPN and disk encryption.",
}


@pytest.fixture
def pg(tmp_path):
    engine = create_engine(Settings(_env_file=None, database_url=URL).database_url)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    settings = Settings(_env_file=None, database_url=URL, upload_dir=tmp_path / "up", embedding_dim=512,
                        chunk_size=300, chunk_overlap=50, top_k=3, similarity_threshold=0.1, rerank="none",
                        condense_followups=False)
    container = build_container(settings, Providers(FakeEmbedder(512), FakeLLM("Per the policy [1].")))
    yield container, engine
    engine.dispose()


def _load(container):
    return {name: container.documents.upload(name, text_.encode()).document for name, text_ in DOCS.items()}


def test_migration_creates_pgvector_schema(pg):
    _, engine = pg
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM pg_extension WHERE extname='vector'")).scalar() == 1
        column_type = conn.execute(text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid='document_chunks'::regclass AND attname='embedding'")).scalar()
        indexes = {row[0] for row in conn.execute(text("SELECT indexname FROM pg_indexes WHERE tablename='document_chunks'"))}
    assert column_type == "vector(512)" and "ix_document_chunks_embedding_hnsw" in indexes
    assert {"documents", "document_chunks", "conversations", "messages"} <= set(inspect(engine).get_table_names())


def test_uses_the_pgvector_store_and_ranks_by_cosine_similarity(pg):
    container, _ = pg
    assert isinstance(container.retriever._store, PgVectorStore)
    _load(container)
    results = container.retriever.retrieve("refund within thirty days")
    assert results[0].filename == "refunds.txt" and 0.5 < results[0].score <= 1.0
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_document_filter_top_k_and_threshold(pg):
    container, _ = pg
    docs = _load(container)
    only = container.retriever.retrieve("refund", document_ids=[docs["shipping.txt"].id], threshold=0.0)
    assert {r.filename for r in only} == {"shipping.txt"}
    assert len(container.retriever.retrieve("the", top_k=2, threshold=0.0)) == 2
    assert container.retriever.retrieve("quantum chromodynamics zebra") == []


def test_pdf_pages_and_mmr_path_work_on_postgres(pg, tmp_path):
    container, _ = pg
    container.documents.upload("policy.pdf", make_pdf(["Refund rules apply", "Shipping costs vary by region"]))
    hit = container.retriever.retrieve("shipping costs region")[0]
    assert (hit.filename, hit.page) == ("policy.pdf", 2)
    mmr = build_container(container.settings.model_copy(update={"rerank": "mmr"}), container.providers)
    results = mmr.retriever.retrieve("refund shipping", top_k=2, threshold=0.0)
    assert len(results) == 2 and all(r.embedding is None for r in results)


def test_delete_cascades_and_rag_answer_cites_real_sources(pg):
    container, _ = pg
    docs = _load(container)
    answer = container.rag.answer("refund within thirty days", [])
    assert answer.sources[0].filename == "refunds.txt" and answer.sources[0].cited
    container.documents.delete(docs["refunds.txt"].id)
    assert all(r.filename != "refunds.txt" for r in container.retriever.retrieve("refund", threshold=-1.0))
    assert container.documents.stats().documents == 2


def test_conversations_with_json_sources_persist(pg):
    container, _ = pg
    cid = container.conversations.create("hello")
    container.conversations.add_message(cid, "assistant", "A", [{"filename": "a.txt", "number": 1, "cited": True}])
    assert container.conversations.messages(cid)[0].sources == [{"filename": "a.txt", "number": 1, "cited": True}]
