"""Database integration under the API: sessions, CRUD, transactions, restarts and migrations (SQLite)."""

import threading

import numpy as np
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, func, inspect, select, text

from app.core.errors import DatabaseUnavailableError, NotFoundError
from app.database.base import Base
from app.database.engine import create_db_engine, session_scope
from app.database.migrate import build_alembic_config, current_revision, head_revision
from app.models.tables import Conversation, Document, DocumentChunk, Message
from backend.main import create_app
from tests.api_support import REFUND, SHIPPING, make_settings, upload_text
from tests.fakes import FakeEmbedder, FakeLLM, Providers
from tests.pdfs import make_pdf

TABLES = {"documents", "document_chunks", "conversations", "messages"}


def _sf(client):
    return client.app_ref.state.container.session_factory


def _count(client, model):
    with session_scope(_sf(client)) as s:
        return s.execute(select(func.count()).select_from(model)).scalar_one()


# ------------------------------------------------------------------ sessions and CRUD
def test_no_connections_leak_after_successes_failures_and_streams(api):
    class Failing(FakeEmbedder):
        fail = False

        def _embed_batch(self, texts):
            if self.fail:
                raise RuntimeError("down")
            return super()._embed_batch(texts)

    embedder = Failing(512)
    with api(llm=FakeLLM("Answer [1]."), embedder=embedder) as (c, _):
        upload_text(c, "a.txt", REFUND)
        c.post("/api/v1/chat", json={"message": "refund within thirty days"})
        with c.stream("POST", "/api/v1/chat/stream", json={"message": "refund"}) as r:
            list(r.iter_lines())
        c.get("/api/v1/documents/00000000-0000-4000-8000-000000000000")       # 404 path
        c.post("/api/v1/chat", json={"message": ""})                            # 422 path
        embedder.fail = True
        assert upload_text(c, "b.txt", SHIPPING).status_code == 502              # failure path
        engine = _sf(c).kw["bind"]
        assert engine.pool.checkedout() == 0


def test_crud_is_visible_in_the_real_tables(api):
    with api(llm=FakeLLM("Answer [1].")) as (c, _):
        doc = c.post("/api/v1/documents", files={"file": ("p.pdf", make_pdf(["Refund rules apply.", "Shipping rules apply."]), "application/pdf")}).json()
        with session_scope(_sf(c)) as s:
            row = s.get(Document, doc["id"])
            assert (row.status, row.file_type, row.page_count, row.chunk_count, len(row.sha256)) == ("indexed", "pdf", 2, 2, 64)
            chunks = s.execute(select(DocumentChunk).where(DocumentChunk.document_id == doc["id"]).order_by(DocumentChunk.chunk_index)).scalars().all()
            assert [ch.page_number for ch in chunks] == [1, 2]
            for chunk in chunks:                                              # embeddings round-trip intact
                assert chunk.embedding.dtype == np.float32 and chunk.embedding.shape == (512,)
                assert abs(float(np.linalg.norm(chunk.embedding)) - 1.0) < 1e-4
        reply = c.post("/api/v1/chat", json={"message": "refund rules"}).json()
        with session_scope(_sf(c)) as s:
            messages = s.execute(select(Message).where(Message.conversation_id == reply["conversation_id"]).order_by(Message.seq)).scalars().all()
            assert [(m.seq, m.role) for m in messages] == [(1, "user"), (2, "assistant")]
            assert messages[1].sources[0]["document_id"] == doc["id"]          # JSON column round-trips
        assert c.delete(f"/api/v1/documents/{doc['id']}").status_code == 204
        assert _count(c, Document) == 0 and _count(c, DocumentChunk) == 0       # chunks cascade with their document
        assert c.delete(f"/api/v1/conversations/{reply['conversation_id']}").status_code == 204
        assert _count(c, Conversation) == 0 and _count(c, Message) == 0


def test_only_the_four_orm_tables_exist_and_none_are_duplicated():
    assert set(Base.metadata.tables) == TABLES


# ------------------------------------------------------------------ transactions
def test_an_exception_inside_a_session_rolls_everything_back(api):
    with api() as (c, _):
        with pytest.raises(ValueError):
            with session_scope(_sf(c)) as s:
                s.add(Conversation(title="will vanish"))
                s.flush()
                raise ValueError("business rule failed")
        assert _count(c, Conversation) == 0


def test_a_database_error_rolls_back_the_whole_transaction_and_is_reported_safely(api):
    with api() as (c, _):
        with pytest.raises(DatabaseUnavailableError) as caught:
            with session_scope(_sf(c)) as s:
                s.add(Conversation(id="keep-me-not", title="valid row in the same transaction"))
                s.flush()
                s.add(Message(conversation_id="does-not-exist", seq=1, role="user", content="orphan"))
        assert "IntegrityError" in str(caught.value) and "orphan" not in caught.value.user_message
        assert _count(c, Conversation) == 0 and _count(c, Message) == 0            # neither row survived


def test_foreign_keys_are_enforced_on_sqlite(api):
    with api() as (c, _):
        with _sf(c)() as s:
            assert s.execute(text("PRAGMA foreign_keys")).scalar() == 1
            assert s.execute(text("PRAGMA journal_mode")).scalar().lower() == "wal"
        with pytest.raises(NotFoundError):
            c.app_ref.state.container.conversations.add_message("00000000-0000-4000-8000-000000000000", "user", "hi")


def test_concurrent_writers_get_unique_contiguous_message_numbers(api):
    with api() as (c, _):
        conversations = c.app_ref.state.container.conversations
        cid = conversations.create("race")
        errors = []

        def writer(n):
            try:
                for i in range(6):
                    conversations.add_message(cid, "user" if i % 2 == 0 else "assistant", f"t{n}-{i}")
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == []
        with session_scope(_sf(c)) as s:
            seqs = sorted(s.execute(select(Message.seq).where(Message.conversation_id == cid)).scalars())
        assert seqs == list(range(1, 49))


def test_parallel_http_requests_all_succeed(api):
    with api() as (c, _):
        upload_text(c, "a.txt", REFUND)
        results, errors = [], []

        def hit():
            try:
                results.append(c.post("/api/v1/chat", json={"message": "refund within thirty days"}).status_code)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=hit) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == [] and results == [200] * 6
        assert _sf(c).kw["bind"].pool.checkedout() == 0


# ------------------------------------------------------------------ persistence across restarts
def test_data_survives_an_application_restart_and_migration_is_a_no_op(api):
    with api(llm=FakeLLM("Answer [1].")) as (c, _):
        doc = upload_text(c, "refunds.txt", REFUND).json()
        cid = c.post("/api/v1/chat", json={"message": "refund within thirty days"}).json()["conversation_id"]
        db_file = c.settings.database_url
    with api(llm=FakeLLM("Answer [1].")) as (c2, _):
        assert c2.settings.database_url == db_file
        assert c2.get(f"/api/v1/documents/{doc['id']}").json()["status"] == "indexed"
        assert c2.get(f"/api/v1/conversations/{cid}").json()["message_count"] == 2
        assert c2.post("/api/v1/chat", json={"message": "refund within thirty days"}).json()["message"]["sources"][0]["filename"] == "refunds.txt"
        assert c2.get("/ready").status_code == 200


def test_stale_schema_without_auto_migrate_refuses_to_start_with_a_fix(tmp_path):
    settings = make_settings(tmp_path, auto_migrate=False)
    from fastapi.testclient import TestClient

    with pytest.raises(DatabaseUnavailableError) as caught:
        with TestClient(create_app(settings, Providers(FakeEmbedder(512), FakeLLM("x")))):
            pass
    assert "python -m app.database.migrate" in caught.value.user_message


# ------------------------------------------------------------------ migrations
@pytest.fixture
def migration_env(tmp_path):
    settings = make_settings(tmp_path, database_url=f"sqlite:///{tmp_path}/mig.db")
    return settings, build_alembic_config(settings), create_engine(settings.database_url)


def test_history_has_a_single_linear_head(migration_env):
    settings, config, _ = migration_env
    script = ScriptDirectory.from_config(config)
    assert script.get_heads() == ["0001"] and [r.revision for r in script.walk_revisions()] == ["0001"]
    assert head_revision(settings) == "0001"


def test_fresh_database_upgrades_and_matches_the_models_exactly(migration_env):
    settings, config, engine = migration_env
    command.upgrade(config, "head")
    assert TABLES <= set(inspect(engine).get_table_names()) and current_revision(engine) == "0001"
    with engine.connect() as conn:
        differences = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata)
    assert differences == []                                    # schema == models, no drift


def test_downgrade_then_upgrade_round_trips_on_a_disposable_database(migration_env):
    settings, config, engine = migration_env
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    assert TABLES.isdisjoint(set(inspect(engine).get_table_names())) and current_revision(engine) is None
    command.upgrade(config, "head")
    assert TABLES <= set(inspect(engine).get_table_names()) and current_revision(engine) == "0001"


def test_upgrading_an_existing_database_keeps_its_data(migration_env):
    settings, config, engine = migration_env
    command.upgrade(config, "head")
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO conversations (id, title, created_at, updated_at) VALUES ('c1', 'kept', '2026-01-01', '2026-01-01')"))
    command.upgrade(config, "head")                              # running it again is harmless
    with engine.connect() as conn:
        assert conn.execute(text("SELECT title FROM conversations WHERE id='c1'")).scalar() == "kept"
    assert current_revision(engine) == "0001"


def test_migrations_run_on_a_fresh_checkout_where_the_data_directory_does_not_exist(tmp_path):
    settings = make_settings(tmp_path, database_url=f"sqlite:///{tmp_path}/not/yet/created/app.db")
    command.upgrade(build_alembic_config(settings), "head")      # this crashed before the ensure_sqlite_directory fix
    engine = create_db_engine(settings)
    assert current_revision(engine) == "0001" and TABLES <= set(inspect(engine).get_table_names())


# ------------------------------------------------------------------ migration failures are explained, not dumped
@pytest.mark.parametrize(
    "orig,expected",
    [
        ('permission denied to create extension "vector"', "CREATE EXTENSION vector;"),
        ("connection refused to host db.internal password=hunter2", "python -m app.database.migrate"),
    ],
)
def test_a_failing_migration_gives_an_actionable_message_without_leaking_details(monkeypatch, tmp_path, orig, expected):
    from sqlalchemy.exc import ProgrammingError

    from app.database import migrate as migrate_module

    def boom(config, revision):
        raise ProgrammingError("CREATE EXTENSION IF NOT EXISTS vector", {}, Exception(orig))

    monkeypatch.setattr(migrate_module.command, "upgrade", boom)
    with pytest.raises(DatabaseUnavailableError) as caught:
        migrate_module.upgrade_to_head(make_settings(tmp_path))
    assert expected in caught.value.user_message
    assert "hunter2" not in caught.value.user_message and "db.internal" not in caught.value.user_message
    assert "hunter2" not in str(caught.value)
