"""Health, readiness, OpenAPI, error envelope, request ids and security headers."""

import pytest
from sqlalchemy import text

from app.database.migrate import current_revision, head_revision
from backend import __version__
from tests.api_support import make_settings


def test_health_is_liveness_only_and_unversioned_alias_exists(client):
    for path in ("/health", "/api/v1/health"):
        r = client.get(path)
        assert r.status_code == 200 and r.json() == {"status": "ok", "version": __version__}


def test_ready_checks_database_and_schema(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"database": "ok", "schema": "ok"}}
    container = client.app_ref.state.container
    engine = container.session_factory.kw["bind"]
    assert current_revision(engine) == head_revision(container.settings) == "0001"


def test_ready_reports_503_when_the_schema_is_behind(client):
    engine = client.app_ref.state.container.session_factory.kw["bind"]
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM alembic_version"))
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable" and r.json()["checks"] == {"database": "ok", "schema": "fail"}
    assert client.get("/health").status_code == 200  # liveness is independent of the database


def test_ready_reports_503_when_the_database_is_gone(client):
    engine = client.app_ref.state.container.session_factory.kw["bind"]
    engine.dispose()
    client.app_ref.state.container.session_factory.kw["bind"] = type(
        "Broken", (), {"connect": lambda self: (_ for _ in ()).throw(RuntimeError("db down"))}
    )()
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["checks"]["database"] == "fail"
    assert "db down" not in r.text


def test_openapi_documents_every_versioned_route_and_the_bearer_scheme(client):
    spec = client.get("/openapi.json").json()
    paths = set(spec["paths"])
    assert {
        "/api/v1/auth/login", "/api/v1/documents", "/api/v1/documents/{document_id}", "/api/v1/chat",
        "/api/v1/chat/stream", "/api/v1/conversations", "/api/v1/conversations/{conversation_id}",
        "/api/v1/knowledge/stats", "/api/v1/knowledge/search", "/api/v1/system/info", "/api/v1/health",
    } <= paths
    assert "/health" not in paths  # the root probe aliases are hidden from the schema
    assert "HTTPBearer" in spec["components"]["securitySchemes"]
    docs = client.get("/docs")
    assert docs.status_code == 200 and "swagger" in docs.text.lower()
    assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"]


def test_docs_can_be_switched_off(api):
    with api(api_docs_enabled=False) as (c, _):
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
        assert c.get("/health").status_code == 200


def test_errors_use_one_envelope_with_a_request_id(client):
    r = client.get("/api/v1/nope", headers={"X-Request-ID": "trace-abc-12345"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found" and r.json()["error"]["request_id"] == "trace-abc-12345"
    assert r.headers["x-request-id"] == "trace-abc-12345"
    assert client.delete("/health").status_code == 405


def test_unsafe_request_ids_are_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert r.headers["x-request-id"] != "bad id\twith spaces" and len(r.headers["x-request-id"]) == 32


def test_validation_errors_do_not_echo_the_submitted_values(client):
    secret = "do-not-echo-this-value"
    r = client.post("/api/v1/chat", json={"message": "", "conversation_id": secret})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert secret not in r.text
    assert all(set(d) == {"loc", "msg", "type"} for d in r.json()["error"]["details"])


def test_security_headers_on_every_response(client):
    for response in (client.get("/health"), client.get("/api/v1/nope"), client.get("/api/v1/knowledge/stats")):
        h = response.headers
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
        assert h["referrer-policy"] == "no-referrer" and h["cache-control"] == "no-store"
        assert "frame-ancestors 'none'" in h["content-security-policy"]
    assert "strict-transport-security" not in client.get("/health").headers  # plain http


def test_unexpected_exceptions_become_a_generic_500_without_details(client):
    def boom():
        raise RuntimeError("secret internal detail /srv/db password=hunter2")

    client.app_ref.state.container.documents.stats = boom
    r = client.get("/api/v1/knowledge/stats")
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error"
    assert "hunter2" not in r.text and "RuntimeError" not in r.text
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-request-id"]


def test_startup_fails_fast_when_the_database_is_unreachable(tmp_path, api):
    from fastapi.testclient import TestClient

    from app.core.errors import DatabaseUnavailableError
    from backend.main import create_app
    from tests.fakes import FakeEmbedder, FakeLLM, Providers

    settings = make_settings(tmp_path, database_url=f"sqlite:///{tmp_path}/missing-dir/x.db")
    # a directory where the file should be makes sqlite unable to open it
    (tmp_path / "missing-dir").mkdir()
    (tmp_path / "missing-dir" / "x.db").mkdir()
    with pytest.raises(DatabaseUnavailableError):
        with TestClient(create_app(settings, Providers(FakeEmbedder(512), FakeLLM("x")))):
            pass


def test_placeholder_keys_from_the_example_env_count_as_not_configured(tmp_path):
    from fastapi.testclient import TestClient

    from app.config import Settings

    placeholder = Settings(_env_file=None, llm_api_key="replace-with-your-key", embedding_api_key="  replace-with-your-key ")
    assert placeholder.llm_api_key is None and placeholder.embedding_api_key is None
    assert any("LLM_API_KEY" in p for p in placeholder.runtime_problems()) and placeholder.embedding_problem()
    assert Settings(_env_file=None, llm_api_key="sk-real-looking-value").llm_api_key.get_secret_value() == "sk-real-looking-value"

    # and the API explains it instead of failing at the provider
    from backend.main import create_app
    settings = make_settings(tmp_path, llm_api_key="replace-with-your-key", embedding_api_key="replace-with-your-key")
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/system/info").json()["embedding_api_key_status"] == "missing"
        r = client.post("/api/v1/documents", files={"file": ("a.txt", b"hello world words here", "text/plain")})
        assert r.status_code == 503 and r.json()["error"]["code"] == "not_configured" and "EMBEDDING_API_KEY" in r.json()["error"]["message"]
