import pytest
from alembic import command
from sqlalchemy import inspect, select

from app.config import Settings
from app.core.errors import (
    DatabaseUnavailableError, EmbeddingError, ExtractionError, InvalidFilenameError, UnsupportedFileError,
)
from app.database.engine import create_db_engine, session_scope
from app.database.migrate import build_alembic_config, current_revision, head_revision, upgrade_to_head
from app.models.tables import Document, DocumentChunk
from app.services.container import build_container
from tests.fakes import FakeEmbedder, FakeLLM, Providers
from tests.pdfs import make_pdf


# ---------------- documents ----------------
def test_upload_indexes_pdf_with_real_metadata_and_status_progress(container, settings):
    events = []
    result = container.documents.upload("Policy (v2).pdf", make_pdf(["Refund rules.", "Shipping rules."]),
                                         progress=lambda status, detail: events.append(status))
    doc = result.document
    assert events == ["uploading", "processing", "embedding", "indexed"]
    assert (doc.status, doc.filename, doc.page_count, doc.chunk_count) == ("indexed", "Policy (v2).pdf", 2, 2)
    with session_scope(container.session_factory) as session:
        pages = sorted(session.execute(select(DocumentChunk.page_number)).scalars())
        assert pages == [1, 2]
        stored = session.get(Document, doc.id).stored_name
    assert (settings.upload_dir / stored).exists() and "Policy" not in stored


def test_duplicate_upload_is_not_reprocessed(container, providers):
    first = container.documents.upload("a.txt", b"Some searchable words here.")
    batches_before = len(providers.embedder.batches)
    second = container.documents.upload("renamed.txt", b"Some searchable words here.")
    assert second.duplicate and second.document.id == first.document.id
    assert len(providers.embedder.batches) == batches_before
    assert container.documents.stats().documents == 1


def test_rejected_files_leave_no_trace(container, settings):
    for name, data, error in [("x.exe", b"MZ", UnsupportedFileError), ("../..", b"hi", InvalidFilenameError),
                              ("fake.pdf", b"nope", UnsupportedFileError)]:
        with pytest.raises(error):
            container.documents.upload(name, data)
    assert container.documents.stats().documents == 0
    assert not settings.upload_dir.exists() or not list(settings.upload_dir.iterdir())


def test_extraction_failure_is_recorded_and_cleaned_up(container, settings):
    with pytest.raises(ExtractionError):
        container.documents.upload("scan.pdf", make_pdf([" "]))
    (doc,) = container.documents.list_documents()
    assert doc.status == "failed" and "OCR" in doc.error_message and doc.chunk_count == 0
    assert not list(settings.upload_dir.iterdir())


def test_embedding_failure_marks_failed_and_removes_partial_chunks(settings):
    class Failing(FakeEmbedder):
        def _embed_batch(self, texts):
            raise RuntimeError("provider down")

    container = build_container(settings, Providers(Failing(512), FakeLLM("x")))
    with pytest.raises(EmbeddingError):
        container.documents.upload("a.txt", b"hello world")
    (doc,) = container.documents.list_documents()
    assert doc.status == "failed" and "embed" in doc.error_message.lower()
    with session_scope(container.session_factory) as session:
        assert session.execute(select(DocumentChunk)).first() is None


def test_delete_removes_chunks_and_file(container, settings):
    doc = container.documents.upload("a.txt", b"hello there world").document
    container.documents.delete(doc.id)
    assert container.documents.list_documents() == [] and container.documents.stats().chunks == 0
    assert not list(settings.upload_dir.iterdir())
    container.documents.delete(doc.id)  # deleting twice is harmless


def test_stats_and_listing(container):
    container.documents.upload("one.txt", b"alpha beta gamma")
    container.documents.upload("two.md", b"# Title\n\ndelta epsilon")
    stats = container.documents.stats()
    assert (stats.documents, stats.indexed_documents) == (2, 2) and stats.chunks == 2
    assert {d.filename for d in container.documents.indexed_documents()} == {"one.txt", "two.md"}


# ---------------- conversations ----------------
def test_new_conversation_titles_and_message_persistence(container):
    conversations = container.conversations
    cid = conversations.create("  What is   the refund window for annual plans, exactly, and does it vary by region today? ")
    assert conversations.exists(cid)
    conversations.add_message(cid, "user", "Q1")
    conversations.add_message(cid, "assistant", "A1", [{"filename": "a.txt", "number": 1}])
    conversations.add_message(cid, "user", "Q2")
    messages = conversations.messages(cid)
    assert [(m.role, m.content) for m in messages] == [("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]
    assert messages[1].sources == [{"filename": "a.txt", "number": 1}]
    assert [(m.role, m.content) for m in conversations.history(cid)][-1] == ("user", "Q2")
    (summary,) = conversations.list()
    assert summary.message_count == 3 and len(summary.title) <= 60 and "  " not in summary.title


def test_history_lists_newest_first_and_delete_cascades(container):
    conversations = container.conversations
    old, new = conversations.create("old"), conversations.create("new")
    conversations.add_message(old, "user", "x")
    conversations.add_message(new, "user", "y")  # most recently touched
    assert [c.title for c in conversations.list()] == ["new", "old"]
    conversations.delete(old)
    assert not conversations.exists(old) and conversations.messages(old) == []


def test_conversations_are_independent(container):
    a, b = container.conversations.create("a"), container.conversations.create("b")
    container.conversations.add_message(a, "user", "only in a")
    assert container.conversations.messages(b) == []


# ---------------- migrations ----------------
def test_migrations_create_the_schema_idempotently(tmp_path):
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path}/m.db", embedding_dim=8)
    upgrade_to_head(settings)
    upgrade_to_head(settings)  # safe to repeat
    engine = create_db_engine(settings)
    assert {"documents", "document_chunks", "conversations", "messages"} <= set(inspect(engine).get_table_names())
    assert current_revision(engine) == head_revision(settings) == "0001"
    columns = {c["name"] for c in inspect(engine).get_columns("document_chunks")}
    assert {"document_id", "page_number", "chunk_index", "text", "embedding"} <= columns


def test_migrations_can_be_rolled_back(tmp_path):
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path}/m.db", embedding_dim=8)
    upgrade_to_head(settings)
    command.downgrade(build_alembic_config(settings), "base")
    assert "documents" not in inspect(create_db_engine(settings)).get_table_names()


def test_outdated_schema_is_reported_when_auto_migrate_is_off(tmp_path, providers):
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path}/n.db", upload_dir=tmp_path / "u",
                        embedding_dim=512, auto_migrate=False)
    with pytest.raises(DatabaseUnavailableError) as caught:
        build_container(settings, providers)
    assert "migrate" in caught.value.user_message


def test_unreachable_database_gives_a_friendly_error(tmp_path, providers):
    settings = Settings(_env_file=None, database_url="postgresql://u:p@127.0.0.1:1/none", upload_dir=tmp_path,
                        embedding_dim=512)
    with pytest.raises(DatabaseUnavailableError) as caught:
        build_container(settings, providers)
    assert "temporarily unavailable" in caught.value.user_message and "127.0.0.1" not in caught.value.user_message
