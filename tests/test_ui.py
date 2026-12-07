"""Drives the real Streamlit script (app/main.py) headlessly. Only the external AI services are faked."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app.ui.api_client as api_client_module
from app.config import Settings, get_settings
from app.config.frontend import get_frontend_settings
from app.services.container import build_container
from backend.main import create_app
from fastapi.testclient import TestClient
from tests.fakes import FakeEmbedder, FakeLLM, Providers

APP = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
REFUND = "Customers may request a refund within thirty days of purchase."


def _reset_caches():
    get_settings.cache_clear()
    get_frontend_settings.cache_clear()
    st.cache_resource.clear()


@pytest.fixture
def ui(monkeypatch, tmp_path):
    env = {
        "DATABASE_URL": f"sqlite:///{tmp_path}/ui.db",
        "UPLOAD_DIR": str(tmp_path / "uploads"),
        "EMBEDDING_DIM": "512",
        "LLM_API_KEY": "test-llm-key-123456",
        "EMBEDDING_API_KEY": "test-embedding-key-123456",
        "JWT_SECRET_KEY": "j" * 48,  # only used when APP_PASSWORD is set
        "RATE_LIMIT_PER_MINUTE": "0", "CHAT_RATE_LIMIT_PER_MINUTE": "0",
        "LOGIN_RATE_LIMIT_PER_MINUTE": "0", "UPLOAD_RATE_LIMIT_PER_MINUTE": "0",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    llm = FakeLLM("Refunds are allowed within thirty days [1].")
    providers = Providers(FakeEmbedder(512), llm)
    # The Streamlit script is a client of the FastAPI app. Here the "network" is the in-process app, built
    # when the script first asks for its HTTP client (so env changes made by a test before the run apply).
    started: list[TestClient] = []

    def in_process_backend(frontend_settings):
        client = TestClient(create_app(Settings(_env_file=None), providers))
        client.__enter__()
        started.append(client)
        return client

    monkeypatch.setattr(api_client_module, "build_http_client", in_process_backend)
    _reset_caches()
    yield SimpleNamespaceLike(providers=providers, llm=llm, tmp=tmp_path, env=env)
    _reset_caches()
    for client in started:
        client.__exit__(None, None, None)


class SimpleNamespaceLike:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _seed(ui):
    settings = Settings(_env_file=None, database_url=ui.env["DATABASE_URL"], upload_dir=ui.env["UPLOAD_DIR"], embedding_dim=512)
    build_container(settings, ui.providers).documents.upload("refunds.txt", REFUND.encode())


def _run():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def test_app_starts_without_keys_and_explains_what_is_missing(monkeypatch, ui):
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.delenv("EMBEDDING_API_KEY")
    _reset_caches()
    app = _run()
    warnings = " ".join(w.value for w in app.warning)
    assert "LLM_API_KEY" in warnings and "EMBEDDING_API_KEY" in warnings
    assert len(app.chat_input) == 1 and "Add your first document" in [b.label for b in app.button]


def test_empty_state_offers_suggestions_built_from_real_documents(ui):
    _seed(ui)
    app = _run()
    labels = [b.label for b in app.button]
    assert "Summarize refunds.txt" in labels and "Add your first document" not in labels


def test_question_flows_through_the_real_pipeline_and_history_survives_reruns(ui):
    _seed(ui)
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    assert not app.exception, [e.value for e in app.exception]
    messages = app.session_state["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert "[1]" in messages[1]["content"]
    assert messages[1]["sources"][0]["filename"] == "refunds.txt" and messages[1]["sources"][0]["cited"]
    assert len(app.chat_message) == 2 and any("Sources (1)" in e.label for e in app.expander)
    # the model really received the retrieved passage
    assert REFUND in ui.llm.calls[-1][1][-1].content
    # a rerun does not regenerate or duplicate anything
    calls_before = len(ui.llm.calls)
    app.run()
    assert len(app.session_state["messages"]) == 2 and len(ui.llm.calls) == calls_before


def test_new_chat_clears_the_conversation(ui):
    _seed(ui)
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    next(b for b in app.button if b.key == "new_chat").click().run()
    assert app.session_state["messages"] == [] and app.session_state["conversation_id"] is None


def test_history_reopens_a_saved_conversation(ui):
    _seed(ui)
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    next(b for b in app.button if b.key == "new_chat").click().run()
    app.session_state["page"] = "History"
    app.run()
    next(b for b in app.button if b.key and b.key.startswith("open_")).click().run()
    assert not app.exception
    assert app.session_state["page"] == "Chat" and len(app.session_state["messages"]) == 2


def test_suggestion_click_asks_the_same_real_pipeline(ui):
    _seed(ui)
    app = _run()
    next(b for b in app.button if b.label == "Summarize refunds.txt").click().run()
    assert not app.exception and len(app.session_state["messages"]) == 2


def test_llm_failure_shows_a_friendly_error_and_stores_no_answer(ui):
    _seed(ui)
    def boom(system, messages):
        raise ConnectionError("secret-internal-host:443 refused")
    ui.llm._reply = boom
    app = _run()
    app.chat_input[0].set_value("refund within thirty days").run()
    errors = " ".join(e.value for e in app.error)
    assert "could not be generated" in errors and "secret-internal-host" not in errors
    assert [m["role"] for m in app.session_state["messages"]] == ["user"]


@pytest.mark.parametrize("page", ["Documents", "Knowledge", "History", "Settings"])
def test_every_page_renders(ui, page):
    _seed(ui)
    app = _run()
    app.session_state["page"] = page
    app.run()
    assert not app.exception, [e.value for e in app.exception]


def test_settings_page_never_shows_secrets(ui):
    _seed(ui)
    app = _run()
    app.session_state["page"] = "Settings"
    app.run()
    rendered = " ".join(str(el.value) for el in app.get("html")) + " ".join(m.value for m in app.markdown)
    assert "test-llm-key-123456" not in rendered and "test-embedding-key" not in rendered
    assert "Configured" in rendered


def test_password_gate_blocks_until_correct(ui, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "open-sesame-1")
    _reset_caches()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and len(app.chat_input) == 0 and len(app.text_input) == 1
    app.text_input[0].set_value("wrong")  # form values are committed by the submit click itself
    app.get("form_submit_button")[0].click().run()
    assert any("not correct" in e.value for e in app.error) and len(app.chat_input) == 0
    app.text_input[0].set_value("open-sesame-1")
    app.get("form_submit_button")[0].click().run()
    assert len(app.chat_input) == 1
