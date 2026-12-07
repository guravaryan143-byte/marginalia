"""Page flows driven through the real Streamlit script and the real API: knowledge, history, documents."""

from streamlit.testing.v1 import AppTest

from app.config import Settings
from app.database.engine import session_scope
from app.models.tables import Document
from app.services.container import build_container
from tests.test_ui import APP, REFUND, _reset_caches, _run, _seed, ui  # noqa: F401  (ui is a fixture)


def _page(app, name):
    app.session_state["page"] = name
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def _button(app, prefix):
    return next(b for b in app.button if b.key and b.key.startswith(prefix))


def _html(app):
    return " ".join(str(e.value) for e in app.get("html"))


def _search(app, text):
    app.text_input[0].set_value(text)
    app.get("form_submit_button")[0].click().run()
    assert not app.exception, [e.value for e in app.exception]
    return app


# ------------------------------------------------------------------ knowledge
def test_knowledge_search_returns_real_passages_without_the_model(ui):
    _seed(ui)
    app = _page(_run(), "Knowledge")
    _search(app, "refund within thirty days")
    assert any(e.label == "Sources (1)" for e in app.expander)
    assert "refunds.txt" in _html(app) and REFUND in " ".join(t.value for t in app.get("text"))
    assert ui.llm.calls == []


def test_knowledge_search_handles_blank_and_unmatched_queries(ui):
    _seed(ui)
    app = _page(_run(), "Knowledge")
    _search(app, "   ")
    assert any("Enter a few words" in i.value for i in app.info)
    _search(app, "quantum chromodynamics zebra")
    assert any("No passages matched" in i.value for i in app.info) and not app.expander


def test_knowledge_search_respects_the_document_selection(ui):
    _seed(ui)
    settings = Settings(_env_file=None, database_url=ui.env["DATABASE_URL"], upload_dir=ui.env["UPLOAD_DIR"], embedding_dim=512)
    build_container(settings, ui.providers).documents.upload("shipping.txt", b"Standard shipping is free for orders above fifty dollars.")
    app = _page(_run(), "Knowledge")
    import app.ui.api_client as client_module
    ids = {d["filename"]: d["id"] for d in client_module.build_http_client(None).get("/api/v1/documents").json()["items"]}

    app.session_state["doc_scope"] = [ids["refunds.txt"]]                       # ask about shipping, but only search refunds
    _search(app, "free shipping orders fifty dollars")
    assert not app.expander and any("No passages matched" in i.value for i in app.info)

    app.session_state["doc_scope"] = [ids["shipping.txt"]]
    _search(app, "free shipping orders fifty dollars")
    assert any(e.label == "Sources (1)" for e in app.expander) and "shipping.txt" in _html(app) and "refunds.txt" not in _html(app)


def test_knowledge_search_without_an_embedding_key_explains_instead_of_calling(ui, monkeypatch):
    _seed(ui)
    monkeypatch.delenv("EMBEDDING_API_KEY")
    _reset_caches()
    app = _page(_run(), "Knowledge")
    before = len(ui.providers.embedder.batches)
    _search(app, "refund")
    assert any("EMBEDDING_API_KEY" in w.value for w in app.warning)
    assert len(ui.providers.embedder.batches) == before


def test_knowledge_search_shows_server_errors_as_a_message(ui, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "1")                       # search shares the chat budget
    _seed(ui)
    _reset_caches()
    app = _page(_run(), "Knowledge")
    _search(app, "refund within thirty days")
    _search(app, "refund within thirty days")
    assert any("Too many requests" in e.value for e in app.error)


# ------------------------------------------------------------------ history
def _chat_once(ui):
    _seed(ui)
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    assert not app.exception
    return app


def test_history_lists_the_conversation_and_opening_it_restores_the_messages(ui):
    app = _chat_once(ui)
    cid = app.session_state["conversation_id"]
    app.session_state["messages"] = []
    app.session_state["conversation_id"] = None
    _page(app, "History")
    assert "2 messages" in _html(app)
    _button(app, f"open_{cid}").click().run()
    assert not app.exception
    assert app.session_state["conversation_id"] == cid and [m["role"] for m in app.session_state["messages"]] == ["user", "assistant"]
    assert app.session_state["messages"][1]["sources"][0]["filename"] == "refunds.txt"


def test_deleting_the_open_conversation_clears_the_chat_and_the_backend(ui):
    app = _chat_once(ui)
    cid = app.session_state["conversation_id"]
    _page(app, "History")
    _button(app, f"delconv_{cid}").click().run()
    assert not app.exception
    assert app.session_state["conversation_id"] is None and app.session_state["messages"] == []
    assert any("No conversations yet" in i.value for i in app.info)


def _delete_elsewhere(cid):
    import app.ui.api_client as client_module                                  # another browser session deletes it first
    assert client_module.build_http_client(None).delete(f"/api/v1/conversations/{cid}").status_code == 204


def test_opening_a_conversation_removed_elsewhere_shows_a_message_and_refreshes(ui):
    app = _chat_once(ui)
    cid = app.session_state["conversation_id"]
    _page(app, "History")
    _delete_elsewhere(cid)
    _button(app, f"open_{cid}").click().run()
    assert not app.exception and any("could not be found" in t.value for t in app.toast)
    assert any("No conversations yet" in i.value for i in app.info)             # the stale card is gone after the refresh


def test_deleting_a_conversation_removed_elsewhere_is_not_an_error(ui):
    app = _chat_once(ui)
    cid = app.session_state["conversation_id"]
    _page(app, "History")
    _delete_elsewhere(cid)
    _button(app, f"delconv_{cid}").click().run()
    assert not app.exception and not list(app.toast) and not app.error
    assert any("No conversations yet" in i.value for i in app.info)


# ------------------------------------------------------------------ documents
def test_removing_a_document_deletes_it_and_drops_it_from_the_search_scope(ui):
    _seed(ui)
    app = _page(_run(), "Documents")
    button = _button(app, "del_")
    doc_id = button.key[4:]
    app.session_state["doc_scope"] = [doc_id]
    button.click().run()
    assert not app.exception and "refunds.txt" not in _html(app)
    assert app.session_state["doc_scope"] == [] and any("No documents yet" in i.value for i in app.info)


def test_removing_a_document_that_is_already_gone_is_not_an_error(ui):
    _seed(ui)
    app = _page(_run(), "Documents")
    button = _button(app, "del_")
    import app.ui.api_client as client_module
    assert client_module.build_http_client(None).delete(f"/api/v1/documents/{button.key[4:]}").status_code == 204
    button.click().run()
    assert not app.exception and not app.error and "refunds.txt" not in _html(app)


def test_documents_page_shows_processing_state_and_failures_from_the_backend(ui):
    _seed(ui)
    settings = Settings(_env_file=None, database_url=ui.env["DATABASE_URL"], upload_dir=ui.env["UPLOAD_DIR"], embedding_dim=512)
    container = build_container(settings, ui.providers)
    with session_scope(container.session_factory) as s:
        s.add(Document(filename="big.pdf", file_type="pdf", size_bytes=2048, sha256="a" * 64, status="processing"))
        s.add(Document(filename="broken.pdf", file_type="pdf", size_bytes=10, sha256="b" * 64, status="failed",
                       error_message="No readable text was found. Scanned PDFs need OCR."))
    app = _page(_run(), "Documents")
    html = _html(app)
    assert "big.pdf" in html and "Processing" in html and "broken.pdf" in html and "Failed" in html
    assert any("still being processed" in c.value for c in app.caption)
    assert any("Scanned PDFs need OCR" in c.value for c in app.caption)


def test_documents_page_blocks_uploading_when_the_embedding_key_is_missing(ui, monkeypatch):
    monkeypatch.delenv("EMBEDDING_API_KEY")
    _reset_caches()
    app = _page(_run(), "Documents")
    assert any("EMBEDDING_API_KEY" in w.value for w in app.warning)
