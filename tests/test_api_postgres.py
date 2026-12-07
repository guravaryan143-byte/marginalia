"""The FastAPI backend on the production database: PostgreSQL + pgvector.

Skipped unless TEST_DATABASE_URL points at a disposable database (it is wiped!):
    TEST_DATABASE_URL=postgresql://user:pass@localhost:5432/rag_test python -m pytest -m postgres
"""

import os
import threading
from contextlib import contextmanager

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, inspect, select, text

from app.core.errors import DatabaseUnavailableError
from app.database.base import Base
from app.database.engine import session_scope
from app.database.migrate import build_alembic_config, current_revision, include_object
from app.models.tables import DocumentChunk, Message
from app.retrieval.vector_store import PgVectorStore
from backend.main import create_app
from tests.api_support import make_settings, upload_text
from tests.fakes import FakeEmbedder, FakeLLM, Providers

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [pytest.mark.postgres, pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")]

DOCS = {
    "refunds.txt": "Customers may request a refund within thirty days of purchase.",
    "shipping.txt": "Standard shipping is free for orders above fifty dollars.",
    "security.txt": "All remote work must use the company VPN and disk encryption.",
}


def _wipe():
    engine = create_engine(URL)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    engine.dispose()


@pytest.fixture
def pg_api(tmp_path):
    _wipe()

    @contextmanager
    def start(llm=None, embedder=None, **overrides):
        settings = make_settings(tmp_path, database_url=URL, **overrides)
        app = create_app(settings, Providers(embedder or FakeEmbedder(512), llm or FakeLLM("Per the policy [1].")))
        with TestClient(app) as client:
            client.settings, client.app_ref = settings, app
            yield client

    return start


def _engine(client):
    return client.app_ref.state.container.session_factory.kw["bind"]


def test_the_api_runs_on_pgvector_and_reports_ready(pg_api):
    with pg_api() as c:
        assert c.get("/ready").json() == {"status": "ready", "checks": {"database": "ok", "schema": "ok"}}
        assert isinstance(c.app_ref.state.container.retriever._store, PgVectorStore)
        info = c.get("/api/v1/system/info").json()
        assert info["database"] == "postgresql" and "change-me" not in str(info) and "change-me" not in c.get("/openapi.json").text


def test_upload_search_chat_and_delete_over_http_with_vector_search_in_the_database(pg_api):
    with pg_api() as c:
        ids = {name: upload_text(c, name, body).json()["id"] for name, body in DOCS.items()}
        assert c.get("/api/v1/knowledge/stats").json() == {"documents": 3, "indexed_documents": 3, "chunks": 3}
        hits = c.post("/api/v1/knowledge/search", json={"query": "refund within thirty days"}).json()["results"]
        assert hits[0]["filename"] == "refunds.txt" and hits[0]["score"] > 0.5
        chat = c.post("/api/v1/chat", json={"message": "refund within thirty days"}).json()
        assert chat["message"]["sources"][0]["filename"] == "refunds.txt" and chat["message"]["sources"][0]["cited"]
        scoped = c.post("/api/v1/knowledge/search", json={"query": "refund", "document_ids": [ids["security.txt"]], "threshold": 0}).json()
        assert {r["filename"] for r in scoped["results"]} == {"security.txt"}
        with c.stream("POST", "/api/v1/chat/stream", json={"message": "refund within thirty days"}) as s:
            names = [line.split(":", 1)[1].strip() for line in s.iter_lines() if line.startswith("event:")]
        assert names[0] == "meta" and names[-1] == "done"
        assert c.delete(f"/api/v1/documents/{ids['refunds.txt']}").status_code == 204
        with session_scope(c.app_ref.state.container.session_factory) as s:
            assert s.execute(select(func.count()).select_from(DocumentChunk)).scalar_one() == 2   # cascade on PostgreSQL
        assert c.delete(f"/api/v1/conversations/{chat['conversation_id']}").status_code == 204


def test_concurrent_requests_and_writers_on_postgres(pg_api):
    with pg_api() as c:
        upload_text(c, "refunds.txt", DOCS["refunds.txt"])
        conversations = c.app_ref.state.container.conversations
        cid = conversations.create("race")
        codes, errors = [], []

        def chat():
            try:
                codes.append(c.post("/api/v1/chat", json={"message": "refund within thirty days"}).status_code)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def write(n):
            try:
                for i in range(5):
                    conversations.add_message(cid, "user", f"{n}-{i}")
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=chat) for _ in range(6)] + [threading.Thread(target=write, args=(n,)) for n in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == [] and codes == [200] * 6
        with session_scope(c.app_ref.state.container.session_factory) as s:
            seqs = sorted(s.execute(select(Message.seq).where(Message.conversation_id == cid)).scalars())
        assert seqs == list(range(1, 31))
        assert _engine(c).pool.checkedout() == 0                     # nothing leaked, even after parallel load


def test_failed_indexing_rolls_back_on_postgres_and_leaks_nothing(pg_api):
    class Failing(FakeEmbedder):
        def _embed_batch(self, texts):
            raise RuntimeError("embedding provider down")

    with pg_api(embedder=Failing(512)) as c:
        r = upload_text(c, "a.txt", DOCS["refunds.txt"])
        assert r.status_code == 502 and "provider down" not in r.text
        assert c.get("/api/v1/documents").json()["items"][0]["status"] == "failed"
        assert c.get("/api/v1/knowledge/stats").json()["chunks"] == 0
        assert _engine(c).pool.checkedout() == 0


def test_a_failing_transaction_is_rolled_back_completely(pg_api):
    with pg_api() as c:
        sf = c.app_ref.state.container.session_factory
        with pytest.raises(DatabaseUnavailableError):
            with session_scope(sf) as s:
                s.execute(text("INSERT INTO conversations (id, title, created_at, updated_at) VALUES ('x','t',now(),now())"))
                s.execute(text("INSERT INTO messages (conversation_id, seq, role, content, sources) VALUES ('missing',1,'user','x','[]')"))
        with session_scope(sf) as s:
            assert s.execute(text("SELECT count(*) FROM conversations")).scalar_one() == 0


def test_data_survives_a_restart_and_the_schema_matches_the_models(pg_api):
    with pg_api() as c:
        doc = upload_text(c, "refunds.txt", DOCS["refunds.txt"]).json()
    with pg_api() as c2:                                            # second start over the same database
        assert c2.get(f"/api/v1/documents/{doc['id']}").json()["status"] == "indexed"
        assert c2.post("/api/v1/chat", json={"message": "refund within thirty days"}).json()["message"]["sources"][0]["filename"] == "refunds.txt"
        engine = _engine(c2)
        with engine.connect() as conn:
            diff = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True, "include_object": include_object}), Base.metadata)
        assert diff == [], diff


def test_downgrade_and_upgrade_round_trip_keeps_pgvector_working(pg_api):
    with pg_api() as c:
        engine = _engine(c)
        config = build_alembic_config(c.settings)
        command.downgrade(config, "base")
        assert current_revision(engine) is None and "documents" not in inspect(engine).get_table_names()
        command.upgrade(config, "head")
        assert current_revision(engine) == "0001"
        with engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM pg_extension WHERE extname='vector'")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM pg_indexes WHERE indexname='ix_document_chunks_embedding_hnsw'")).scalar() == 1
        assert upload_text(c, "again.txt", DOCS["shipping.txt"]).status_code == 201     # vector column usable again


def test_production_style_start_without_auto_migrate_refuses_a_stale_database(tmp_path):
    _wipe()
    settings = make_settings(tmp_path, database_url=URL, auto_migrate=False)
    with pytest.raises(DatabaseUnavailableError) as caught:
        with TestClient(create_app(settings, Providers(FakeEmbedder(512), FakeLLM("x")))):
            pass
    assert "python -m app.database.migrate" in caught.value.user_message
