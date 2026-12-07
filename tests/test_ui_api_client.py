"""The Streamlit-side API client: failure handling, streaming, request economy, and decoupling."""

import ast
import json
from pathlib import Path

import httpx
import pytest

from app.config.frontend import FrontendSettings
from app.ui.api_client import (
    API, ApiClient, ApiError, AuthRequired, BackendUnavailable, build_http_client, parse_sse,
)

DOC = {"id": "d1", "filename": "a.txt", "file_type": "text", "size_bytes": 5, "status": "indexed", "error_message": None,
       "page_count": None, "chunk_count": 1, "created_at": "2026-01-01T00:00:00+00:00"}


def settings(**kw) -> FrontendSettings:
    return FrontendSettings(_env_file=None, **kw)


def client_for(handler, token=None, **kw) -> ApiClient:
    """A real httpx.Client whose 'network' is a function, so timeouts and errors are the real httpx ones."""
    s = settings(**kw)
    http = httpx.Client(base_url=s.api_base_url, transport=httpx.MockTransport(handler))
    return ApiClient(http, s, token=token)


def envelope(status, code, message, **headers):
    return httpx.Response(status, json={"error": {"code": code, "message": message}}, headers=headers)


# ------------------------------------------------------------------ backend unavailable and timeouts
def test_backend_not_running_gives_an_actionable_message_not_a_traceback():
    s = settings(api_base_url="http://127.0.0.1:9")            # nothing listens on the discard port
    api = ApiClient(build_http_client(s), s)
    with pytest.raises(BackendUnavailable) as caught:
        api.stats()
    message = caught.value.user_message
    assert "http://127.0.0.1:9" in message and "uvicorn backend.main:create_app --factory" in message
    assert "Traceback" not in message and "ConnectError" not in message


@pytest.mark.parametrize("exc,expected,kind", [
    (httpx.ConnectTimeout("t"), "Cannot reach", BackendUnavailable),
    (httpx.ReadTimeout("t"), "took too long", ApiError),
    (httpx.WriteTimeout("t"), "took too long", ApiError),
    (httpx.RemoteProtocolError("peer closed"), "interrupted", BackendUnavailable),
])
def test_network_failures_are_translated(exc, expected, kind):
    def handler(request):
        raise exc

    with pytest.raises(kind) as caught:
        client_for(handler).list_documents()
    assert expected in caught.value.user_message and "peer closed" not in caught.value.user_message


def test_requests_carry_timeouts_and_uploads_get_the_long_one():
    seen = {}

    def handler(request):
        seen[request.url.path] = request.extensions["timeout"]
        return httpx.Response(201, json={**DOC, "duplicate": False}) if request.method == "POST" else httpx.Response(200, json={"items": [DOC], "total": 1})

    api = client_for(handler, api_timeout_seconds=12, api_upload_timeout_seconds=300)
    api.list_documents()
    api.upload("a.txt", b"hello")
    assert seen[f"{API}/documents"]  # last write wins per path; check both explicitly below
    timeouts = []

    def capture(request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(201, json={**DOC, "duplicate": False}) if request.method == "POST" else httpx.Response(200, json={"items": [], "total": 0})

    api = client_for(capture, api_timeout_seconds=12, api_upload_timeout_seconds=300)
    api.list_documents()
    api.upload("a.txt", b"hello")
    assert (timeouts[0]["read"], timeouts[0]["connect"]) == (12, 5.0)
    assert (timeouts[1]["read"], timeouts[1]["connect"]) == (300, 5.0)


# ------------------------------------------------------------------ error mapping
def test_server_errors_surface_the_safe_message_status_and_code():
    api = client_for(lambda r: envelope(415, "unsupported_file", "This file type is not supported."))
    with pytest.raises(ApiError) as caught:
        api.upload("x.exe", b"MZ")
    assert (caught.value.user_message, caught.value.status, caught.value.code) == ("This file type is not supported.", 415, "unsupported_file")


@pytest.mark.parametrize("status,html,expected", [(502, "<html>Bad Gateway</html>", "could not complete"),
                                                  (503, "upstream down", "temporarily unavailable"),
                                                  (504, "gateway timed out page", "took too long"), (500, "oops", "could not be completed")])
def test_non_json_error_pages_from_a_proxy_become_generic_messages(status, html, expected):
    with pytest.raises(ApiError) as caught:
        client_for(lambda r: httpx.Response(status, text=html)).stats()
    assert expected in caught.value.user_message and html not in caught.value.user_message


def test_rate_limit_message_includes_the_wait():
    api = client_for(lambda r: envelope(429, "rate_limited", "Too many requests. Please wait a moment and try again.", **{"Retry-After": "17"}))
    with pytest.raises(ApiError) as caught:
        api.stats()
    assert "17 s" in caught.value.user_message and caught.value.status == 429


def test_401_means_sign_in_again_except_for_the_login_call_itself():
    api = client_for(lambda r: envelope(401, "unauthorized", "Your session has expired. Sign in again."), token="t")
    with pytest.raises(AuthRequired):
        api.stats()
    wrong = client_for(lambda r: envelope(401, "unauthorized", "That password is not correct."))
    with pytest.raises(ApiError) as caught:
        wrong.login("nope")
    assert not isinstance(caught.value, AuthRequired) and "not correct" in caught.value.user_message


def test_token_is_sent_only_when_present_and_never_in_the_url():
    seen = []
    handler = lambda r: (seen.append(r), httpx.Response(200, json={"documents": 0, "indexed_documents": 0, "chunks": 0}))[1]  # noqa: E731
    client_for(handler).stats()
    client_for(handler, token="abc.def.ghi").stats()
    assert "authorization" not in seen[0].headers and seen[1].headers["authorization"] == "Bearer abc.def.ghi"
    assert "abc.def.ghi" not in str(seen[1].url)


def test_ready_treats_503_as_an_answer_not_an_error():
    body = {"status": "unavailable", "checks": {"database": "fail", "schema": "fail"}}
    assert client_for(lambda r: httpx.Response(503, json=body)).ready() == body


# ------------------------------------------------------------------ request economy (no duplicate calls)
def test_repeated_reads_in_one_run_hit_the_network_once_and_changes_invalidate_them():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/knowledge/stats"):
            return httpx.Response(200, json={"documents": 1, "indexed_documents": 1, "chunks": 1})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"items": [DOC], "total": 1})

    api = client_for(handler)
    for _ in range(3):
        api.stats()
    api.list_documents(), api.indexed_documents(), api.list_documents()
    assert calls == [("GET", f"{API}/knowledge/stats"), ("GET", f"{API}/documents")]
    api.delete_document("d1")
    api.list_documents(), api.stats()
    assert [c for c in calls if c[0] == "GET"].count(("GET", f"{API}/documents")) == 2   # refetched after the change
    assert len(calls) == 5


# ------------------------------------------------------------------ streaming
def sse(*events) -> bytes:
    return "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in events).encode()


def test_stream_yields_events_in_order_and_sends_the_right_request():
    seen = {}

    def handler(request):
        seen["body"], seen["auth"] = json.loads(request.content), request.headers.get("authorization")
        return httpx.Response(200, content=sse(("meta", {"conversation_id": "c"}), ("token", {"text": "Hi "}), ("token", {"text": "there"}), ("done", {"x": 1})),
                              headers={"content-type": "text/event-stream"})

    api = client_for(handler, token="tok")
    events = list(api.stream_chat("hello", conversation_id="c", document_ids=["d1"], top_k=4, threshold=0.3))
    assert [e.name for e in events] == ["meta", "token", "token", "done"]
    assert seen["body"] == {"message": "hello", "conversation_id": "c", "document_ids": ["d1"], "top_k": 4, "threshold": 0.3}
    assert seen["auth"] == "Bearer tok"
    list(api.stream_chat("x"))
    assert seen["body"] == {"message": "x"}                    # unset options are omitted, not sent as null


def test_http_errors_before_streaming_raise_instead_of_yielding():
    api = client_for(lambda r: envelope(404, "not_found", "This conversation could not be found."))
    stream = api.stream_chat("hi", conversation_id="gone")
    with pytest.raises(ApiError) as caught:
        next(stream)
    assert caught.value.status == 404 and "could not be found" in caught.value.user_message


def test_a_connection_lost_mid_stream_is_reported_after_the_tokens_already_received():
    class Dropping(httpx.SyncByteStream):
        def __iter__(self):
            yield sse(("meta", {"conversation_id": "c"}), ("token", {"text": "part"}))
            raise httpx.ReadError("connection reset")

    api = client_for(lambda r: httpx.Response(200, stream=Dropping(), headers={"content-type": "text/event-stream"}))
    received = []
    with pytest.raises(BackendUnavailable):
        for event in api.stream_chat("hi"):
            received.append(event.name)
    assert received == ["meta", "token"]


def test_silence_during_streaming_times_out_with_a_clear_message():
    class Stalled(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadTimeout("no data")
            yield b""  # pragma: no cover

    api = client_for(lambda r: httpx.Response(200, stream=Stalled()))
    with pytest.raises(ApiError) as caught:
        list(api.stream_chat("hi"))
    assert "took too long" in caught.value.user_message


def test_sse_parser_handles_comments_multiline_data_and_garbage():
    lines = [": keep-alive", "event: token", 'data: {"text":', 'data: "a b"}', "", "id: 5", "event: done", 'data: {"ok": true}', ""]
    assert [(e.name, e.data) for e in parse_sse(iter(lines))] == [("token", {"text": "a b"}), ("done", {"ok": True})]
    with pytest.raises(ApiError):
        list(parse_sse(iter(["event: token", "data: {not json", ""])))


def test_upload_maps_extensions_to_content_types_and_clears_the_cache_even_on_failure():
    seen = []

    def handler(request):
        if request.method == "POST":
            seen.append(request.content)
            return envelope(422, "extraction_failed", "No readable text was found.")
        return httpx.Response(200, json={"items": [DOC], "total": 1})

    api = client_for(handler)
    api.list_documents()
    with pytest.raises(ApiError):
        api.upload("Report.PDF", b"%PDF-1.4")
    assert b"application/pdf" in seen[0] and b'filename="Report.PDF"' in seen[0]
    assert api._cache == {}                                     # a failed upload may still have created a failed document row


# ------------------------------------------------------------------ the UI is decoupled from the server side
FORBIDDEN = ("app.services", "app.database", "app.llm", "app.embeddings", "app.retrieval", "app.rag", "app.models",
             "app.ingestion", "app.config.settings", "sqlalchemy", "anthropic", "openai", "alembic")


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            if node.module == "app.config":
                yield from (f"app.config.{a.name}" for a in node.names)


def test_streamlit_code_imports_nothing_that_touches_the_database_or_ai_providers():
    root = Path(__file__).resolve().parents[1]
    files = [root / "app" / "main.py", *sorted((root / "app" / "ui").rglob("*.py"))]
    offenders = {f.name: [m for m in _imports(f) if m.startswith(FORBIDDEN) or m == "app.config.Settings"] for f in files}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_frontend_settings_never_load_api_keys_or_the_database_url(monkeypatch):
    for name, value in {"LLM_API_KEY": "sk-secret-llm", "EMBEDDING_API_KEY": "sk-secret-emb", "APP_PASSWORD": "pw-secret",
                        "JWT_SECRET_KEY": "j" * 48, "DATABASE_URL": "postgresql://u:dbpass@h/db"}.items():
        monkeypatch.setenv(name, value)
    loaded = FrontendSettings(_env_file=None)
    assert not any(k in loaded.model_dump() for k in ("llm_api_key", "embedding_api_key", "app_password", "jwt_secret_key", "database_url"))
    assert not any(secret in repr(loaded) for secret in ("sk-secret-llm", "sk-secret-emb", "pw-secret", "dbpass"))
    assert FrontendSettings(_env_file=None, api_base_url="http://api.example:9000/").api_base_url == "http://api.example:9000"
    with pytest.raises(ValueError):
        FrontendSettings(_env_file=None, api_base_url="ftp://nope")
