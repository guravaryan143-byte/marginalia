"""The real Streamlit script talking to the real FastAPI app (in-process): error states and economy."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import app.ui.api_client as api_client_module
from app.config import Settings
from app.ui.api_client import ApiClient
from app.config.frontend import FrontendSettings
from app.ui.pages import documents
from backend.core.security import create_access_token
from tests.test_ui import APP, REFUND, _reset_caches, _run, _seed, ui  # noqa: F401  (ui is a fixture)

PASSWORD = "open-sesame-1"
JWT = "j" * 48


def _with_password(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", PASSWORD)
    _reset_caches()


def _unlock(app):
    app.text_input[0].set_value(PASSWORD)
    app.get("form_submit_button")[0].click().run()
    assert not app.exception and len(app.chat_input) == 1
    return app


def test_unreachable_backend_shows_one_clear_error_with_a_retry_button(ui, monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")      # nothing listens on the discard port
    monkeypatch.setattr(api_client_module, "build_http_client", lambda s: httpx.Client(base_url=s.api_base_url, timeout=2))
    _reset_caches()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert len(app.error) == 1 and "Cannot reach the Marginalia API at http://127.0.0.1:9" in app.error[0].value
    assert "uvicorn backend.main:create_app" in app.error[0].value and "Traceback" not in app.error[0].value
    assert "Try again" in [b.label for b in app.button] and len(app.chat_input) == 0


def test_expired_session_returns_to_the_sign_in_form(ui, monkeypatch):
    _with_password(monkeypatch)
    app = _unlock(AppTest.from_file(APP, default_timeout=30).run())
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    expired, _ = create_access_token(Settings(_env_file=None, app_password=PASSWORD, jwt_secret_key=JWT), now=past)
    app.session_state["api_token"] = expired
    app.run()
    assert not app.exception and len(app.text_input) == 1 and len(app.chat_input) == 0
    assert "api_token" not in app.session_state


def test_sign_out_clears_the_token(ui, monkeypatch):
    _with_password(monkeypatch)
    app = _unlock(AppTest.from_file(APP, default_timeout=30).run())
    app.session_state["page"] = "Settings"
    app.run()
    next(b for b in app.button if b.label == "Sign out").click().run()
    assert len(app.text_input) == 1 and len(app.chat_input) == 0 and "api_token" not in app.session_state


def test_password_never_reaches_the_ui_process_state_and_token_is_not_rendered(ui, monkeypatch):
    _with_password(monkeypatch)
    app = _unlock(AppTest.from_file(APP, default_timeout=30).run())
    token = app.session_state["api_token"]
    rendered = " ".join(str(e.value) for e in app.get("html")) + " ".join(m.value for m in app.markdown)
    assert token not in rendered and PASSWORD not in rendered and PASSWORD not in str(dict(app.session_state))


def test_rate_limited_chat_shows_a_friendly_error_and_keeps_the_conversation(ui, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "1")
    _seed(ui)
    _reset_caches()
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    assert [m["role"] for m in app.session_state["messages"]] == ["user", "assistant"]
    app.chat_input[0].set_value("and again").run()
    assert not app.exception and any("Too many requests" in e.value for e in app.error)
    assert [m["role"] for m in app.session_state["messages"]] == ["user", "assistant", "user"]
    assert app.session_state["conversation_id"] is not None


def test_a_conversation_deleted_elsewhere_is_reported_and_reset(ui):
    _seed(ui)
    app = _run()
    app.session_state["conversation_id"] = "00000000-0000-4000-8000-000000000000"
    app.chat_input[0].set_value("refund within thirty days").run()
    assert not app.exception and any("could not be found" in e.value for e in app.error)
    assert app.session_state["conversation_id"] is None
    app.chat_input[0].set_value("refund within thirty days").run()          # the next question simply starts a new chat
    assert app.session_state["conversation_id"] is not None and app.session_state["messages"][-1]["role"] == "assistant"


def test_streamed_answer_and_citations_arrive_through_the_api(ui):
    _seed(ui)
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    answer = app.session_state["messages"][1]
    assert answer["content"] == "Refunds are allowed within thirty days [1]."
    source = answer["sources"][0]
    assert (source["number"], source["filename"], source["cited"], source["excerpt"]) == (1, "refunds.txt", True, REFUND)
    assert app.session_state["last_retrieval"]["passages"] == 1 and app.session_state["conversation_id"]


def test_one_page_render_asks_the_backend_for_each_thing_once(ui, monkeypatch):
    _seed(ui)
    calls: Counter = Counter()
    original = TestClient.request

    def counting(self, method, url, *args, **kwargs):
        calls[(method, str(url).split("?")[0])] += 1
        return original(self, method, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "request", counting)
    _run()
    assert calls[("GET", "/api/v1/auth/status")] == 1 and calls[("GET", "/api/v1/system/info")] == 1
    assert calls[("GET", "/api/v1/knowledge/stats")] == 1 and calls[("GET", "/api/v1/documents")] == 1
    assert sum(calls.values()) == 4


def test_a_rerun_does_not_resend_the_question(ui):
    _seed(ui)
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    before = len(ui.llm.calls)
    app.run()
    app.run()
    assert len(ui.llm.calls) == before


# ------------------------------------------------------------------ documents through the API
SCRIPT = """
import streamlit as st
import tests.test_ui_integration as h
from app.ui.pages import documents
st.session_state["report"] = documents.ingest_files(h.STATE["api"], h.STATE["files"])
"""
STATE: dict = {}


def _file(name, data):
    return SimpleNamespace(name=name, getvalue=lambda: data)


def test_document_upload_duplicate_rejection_and_removal_flow(ui):
    http = api_client_module.build_http_client(None)               # the in-process backend from the fixture
    api = ApiClient(http, FrontendSettings(_env_file=None))
    STATE["api"] = api

    def ingest(*files):
        STATE["files"] = list(files)
        app = AppTest.from_string(SCRIPT, default_timeout=30).run()
        assert not app.exception, [e.value for e in app.exception]
        return app.session_state["report"]

    assert ingest(_file("refunds.txt", REFUND.encode())) == [("refunds.txt", True, "1 passage indexed")]
    assert ingest(_file("copy.txt", REFUND.encode())) == [("copy.txt", True, "already indexed")]
    report = ingest(_file("virus.exe", b"MZ"), _file("fake.pdf", b"not a pdf"), _file("ok.md", b"# Title\n\nSome notes."))
    assert [(n, ok) for n, ok, _ in report] == [("virus.exe", False), ("fake.pdf", False), ("ok.md", True)]
    assert "not supported" in report[0][2] and "not a valid PDF" in report[1][2]

    api._changed()
    docs = api.list_documents()
    assert sorted(d.filename for d in docs) == ["ok.md", "refunds.txt"] and all(d.status == "indexed" for d in docs)
    assert api.stats().indexed_documents == 2
    api.delete_document(docs[0].id)
    api._changed()
    assert len(api.list_documents()) == 1 and api.stats().documents == 1


def test_documents_page_lists_status_and_chunks_from_the_backend(ui):
    _seed(ui)
    app = _run()
    app.session_state["page"] = "Documents"
    app.run()
    assert not app.exception
    html = " ".join(str(e.value) for e in app.get("html"))
    assert "refunds.txt" in html and "Indexed" in html and "1 passage" in html
    assert any(b.key and b.key.startswith("refresh_docs") for b in app.button)
