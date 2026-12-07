"""Authentication, authorisation, rate limiting, CORS, startup validation and secret hygiene."""

import json
import logging
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from pydantic import ValidationError

from app.config import Settings, load_settings
from app.core.errors import ConfigurationError
from app.core.logging import JsonRedactingFormatter
from backend.core.config import validate_startup
from backend.core.security import (
    AUDIENCE, ISSUER, SlidingWindowLimiter, create_access_token, decode_access_token, verify_password,
)
from backend.main import create_app
from tests.api_support import (
    JWT_SECRET, LLM_KEY, PASSWORD, REFUND, make_settings, parse_sse, upload_text,
)
from tests.fakes import FakeEmbedder, FakeLLM, Providers

AUTH = dict(app_password=PASSWORD, jwt_secret_key=JWT_SECRET)
UUID = "00000000-0000-4000-8000-000000000000"
PUBLIC = {("GET", "/api/v1/health"), ("GET", "/api/v1/ready"), ("GET", "/api/v1/auth/status"), ("POST", "/api/v1/auth/login")}


def _login(client, password=PASSWORD):
    return client.post("/api/v1/auth/login", json={"password": password})


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


def _claims(**changes):
    now = datetime.now(timezone.utc)
    claims = {"sub": "workspace", "iss": ISSUER, "aud": AUDIENCE, "iat": now, "nbf": now, "exp": now + timedelta(minutes=5)}
    claims.update(changes)
    return {k: v for k, v in claims.items() if v is not None}


# ------------------------------------------------------------------ login and tokens
def test_auth_status_tells_the_ui_whether_a_password_is_needed(api):
    with api() as (c, _):
        assert c.get("/api/v1/auth/status").json() == {"auth_required": False}
    with api(**AUTH) as (c, _):
        assert c.get("/api/v1/auth/status").json() == {"auth_required": True}


def test_login_issues_a_short_lived_signed_token_that_unlocks_the_api(api):
    with api(**AUTH) as (c, _):
        r = _login(c)
        assert r.status_code == 200 and r.json()["token_type"] == "bearer" and r.json()["expires_in"] == 30 * 60
        token = r.json()["access_token"]
        claims = jwt.decode(token, JWT_SECRET, algorithms=["HS256"], audience=AUDIENCE, issuer=ISSUER)
        assert claims["sub"] == "workspace" and claims["exp"] - claims["iat"] == 30 * 60 and claims["jti"]
        assert PASSWORD not in token and PASSWORD not in json.dumps(claims)
        assert c.get("/api/v1/knowledge/stats", headers=_bearer(token)).status_code == 200


def test_wrong_or_missing_password_is_rejected_without_hints(api):
    with api(**AUTH) as (c, _):
        for bad in ("wrong", PASSWORD + " ", PASSWORD.upper(), "x" * 200):
            r = _login(c, bad)
            assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
            assert r.json()["error"]["message"] == "That password is not correct."
        assert c.post("/api/v1/auth/login", json={"password": ""}).status_code == 422
        assert c.post("/api/v1/auth/login", json={"password": "x" * 201}).status_code == 422
        assert c.post("/api/v1/auth/login", json={}).status_code == 422
        assert c.post("/api/v1/auth/login", json={"password": PASSWORD, "extra": 1}).status_code == 422


def test_login_without_a_configured_password_is_refused(client):
    r = _login(client, "anything")
    assert r.status_code == 503 and "no password" in r.json()["error"]["message"]


def test_every_protected_route_requires_a_valid_token(api):
    with api(**AUTH) as (c, _):
        spec = c.get("/openapi.json").json()
        checked = 0
        for path, operations in spec["paths"].items():
            for method in operations:
                if (method.upper(), path) in PUBLIC:
                    continue
                url = path.replace("{document_id}", UUID).replace("{conversation_id}", UUID)
                for headers in ({}, {"Authorization": "Bearer not-a-jwt"}, {"Authorization": "Basic Zm9vOmJhcg=="}, {"Authorization": "Bearer"}):
                    r = c.request(method.upper(), url, headers=headers, json={} if method != "get" and method != "delete" else None)
                    assert r.status_code == 401, (method, path, headers, r.status_code)
                    assert r.json()["error"]["code"] == "unauthorized"
                checked += 1
        assert checked >= 11
        for method, path in PUBLIC:
            assert c.request(method, path, json={"password": "x"}).status_code != 401 or path.endswith("login")


def test_unauthorised_requests_cannot_touch_data(api):
    with api(**AUTH) as (c, _):
        token = _login(c).json()["access_token"]
        doc = upload_text(c, "a.txt", REFUND, headers=_bearer(token)).json()
        assert upload_text(c, "b.txt", "other text here").status_code == 401
        assert c.delete(f"/api/v1/documents/{doc['id']}").status_code == 401
        assert c.get(f"/api/v1/documents/{doc['id']}").status_code == 401
        assert c.get("/api/v1/documents", headers=_bearer(token)).json()["total"] == 1   # nothing changed
        with c.stream("POST", "/api/v1/chat/stream", json={"message": "refund"}) as r:
            assert r.status_code == 401 and "text/event-stream" not in r.headers["content-type"]


@pytest.mark.filterwarnings("ignore::jwt.warnings.InsecureKeyLengthWarning")  # the HS512 forgery uses a short key on purpose
@pytest.mark.parametrize(
    "build,message",
    [
        (lambda: jwt.encode(_claims(), "k" * 48, algorithm="HS256"), None),                       # wrong secret
        (lambda: jwt.encode(_claims(), JWT_SECRET, algorithm="HS512"), None),                     # wrong algorithm
        (lambda: jwt.encode(_claims(aud="other"), JWT_SECRET, algorithm="HS256"), None),          # wrong audience
        (lambda: jwt.encode(_claims(iss="other"), JWT_SECRET, algorithm="HS256"), None),          # wrong issuer
        (lambda: jwt.encode(_claims(exp=None), JWT_SECRET, algorithm="HS256"), None),             # no expiry
        (lambda: jwt.encode(_claims(sub=None), JWT_SECRET, algorithm="HS256"), None),             # no subject
        (lambda: jwt.encode(_claims(nbf=datetime.now(timezone.utc) + timedelta(minutes=5)), JWT_SECRET, algorithm="HS256"), None),
        (lambda: jwt.encode(_claims(), key=None, algorithm="none"), None),                        # unsigned
        (lambda: jwt.encode(_claims(), JWT_SECRET, algorithm="HS256")[:-4] + "AAAA", None),       # tampered signature
        (lambda: jwt.encode(_claims(exp=datetime.now(timezone.utc) - timedelta(seconds=5)), JWT_SECRET, algorithm="HS256"), "expired"),
    ],
    ids=["wrong-secret", "wrong-alg", "wrong-aud", "wrong-iss", "no-exp", "no-sub", "not-yet-valid", "alg-none", "tampered", "expired"],
)
def test_forged_expired_or_malformed_tokens_are_rejected(api, build, message):
    with api(**AUTH) as (c, _):
        r = c.get("/api/v1/knowledge/stats", headers=_bearer(build()))
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
        assert (message in r.json()["error"]["message"].lower()) if message else True


def test_token_expiry_is_enforced_by_the_clock(tmp_path):
    settings = make_settings(tmp_path, **AUTH, access_token_expire_minutes=1)
    old = datetime.now(timezone.utc) - timedelta(minutes=2)
    token, lifetime = create_access_token(settings, now=old)
    assert lifetime == 60
    with pytest.raises(Exception) as caught:
        decode_access_token(settings, token)
    assert "expired" in caught.value.user_message.lower()
    fresh, _ = create_access_token(settings)
    assert decode_access_token(settings, fresh)["sub"] == "workspace"


def test_password_check_is_exact_and_needs_a_configured_password(tmp_path):
    s = make_settings(tmp_path, **AUTH)
    assert verify_password(s, PASSWORD) and not verify_password(s, PASSWORD + "x") and not verify_password(s, "")
    assert not verify_password(make_settings(tmp_path), "anything")


# ------------------------------------------------------------------ startup validation
def test_password_without_a_strong_jwt_secret_refuses_to_start(tmp_path):
    for secret in (None, "short", "x" * 31):
        settings = make_settings(tmp_path, app_password=PASSWORD, jwt_secret_key=secret)
        with pytest.raises(ConfigurationError) as caught:
            create_app(settings, Providers(FakeEmbedder(512), FakeLLM("x")))
        assert "JWT_SECRET_KEY" in caught.value.user_message and "secrets.token_urlsafe" in caught.value.user_message
    validate_startup(make_settings(tmp_path, **AUTH))  # a strong secret is accepted


@pytest.mark.parametrize("algorithm,length,ok", [("HS256", 32, True), ("HS256", 31, False), ("HS384", 47, False),
                                                  ("HS384", 48, True), ("HS512", 63, False), ("HS512", 64, True)])
def test_jwt_secret_must_be_as_long_as_the_chosen_hash(tmp_path, algorithm, length, ok):
    settings = make_settings(tmp_path, app_password=PASSWORD, jwt_secret_key="s" * length, jwt_algorithm=algorithm)
    if ok:
        validate_startup(settings)
    else:
        with pytest.raises(ConfigurationError) as caught:
            validate_startup(settings)
        assert f"at least {dict(HS256=32, HS384=48, HS512=64)[algorithm]}" in caught.value.user_message


def test_open_workspace_and_auto_migrate_are_flagged_as_warnings(tmp_path):
    warnings = validate_startup(make_settings(tmp_path))
    assert any("APP_PASSWORD is not set" in w for w in warnings)
    pg = make_settings(tmp_path, database_url="postgresql://u:p@h/db", auto_migrate=True, **AUTH)
    assert any("AUTO_MIGRATE" in w for w in validate_startup(pg))
    assert not any("AUTO_MIGRATE" in w for w in validate_startup(make_settings(tmp_path, database_url="postgresql://u:p@h/db", auto_migrate=False, **AUTH)))


@pytest.mark.parametrize("value", ["*", "http://a.example,*", "https://*.example.com", "ftp://x", "localhost:8501"])
def test_cors_wildcards_and_bad_origins_are_rejected(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cors_origins=value)


def test_cors_origins_are_normalised_and_settings_validated(monkeypatch, tmp_path):
    s = Settings(_env_file=None, cors_origins=" http://localhost:8501/ , https://app.example.com ")
    assert s.cors_origin_list == ["http://localhost:8501", "https://app.example.com"]
    monkeypatch.chdir(tmp_path)
    for name, value in (("ACCESS_TOKEN_EXPIRE_MINUTES", "0"), ("ACCESS_TOKEN_EXPIRE_MINUTES", "99999"), ("JWT_ALGORITHM", "none"),
                        ("API_BASE_URL", "localhost:8000"), ("RATE_LIMIT_PER_MINUTE", "-1"), ("API_TIMEOUT_SECONDS", "0")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ConfigurationError):
            load_settings()
        monkeypatch.delenv(name)
    assert Settings(_env_file=None, api_base_url="http://127.0.0.1:8000/").api_base_url == "http://127.0.0.1:8000"


# ------------------------------------------------------------------ rate limiting
def test_limiter_counts_per_key_and_frees_slots_as_the_window_moves():
    now = [0.0]
    limiter = SlidingWindowLimiter(2, 60, clock=lambda: now[0])
    assert limiter.hit("a") == (True, 0) and limiter.hit("a") == (True, 0)
    allowed, retry = limiter.hit("a")
    assert not allowed and 1 <= retry <= 61
    assert limiter.hit("b") == (True, 0)                 # other clients are unaffected
    now[0] = 59.0
    assert not limiter.hit("a")[0]
    now[0] = 61.0
    assert limiter.hit("a")[0]
    assert SlidingWindowLimiter(0).hit("x") == (True, 0)  # 0 disables


def test_limiter_does_not_grow_without_bound():
    now = [0.0]
    limiter = SlidingWindowLimiter(1, 10, clock=lambda: now[0], max_keys=50)
    for i in range(200):
        now[0] += 1
        limiter.hit(f"ip-{i}")
    assert len(limiter._hits) <= 60


def test_global_rate_limit_returns_429_with_retry_after_and_spares_probes(api):
    with api(rate_limit_per_minute=5) as (c, _):
        codes = [c.get("/api/v1/knowledge/stats").status_code for _ in range(7)]
        assert codes == [200] * 5 + [429] * 2
        r = c.get("/api/v1/knowledge/stats")
        assert r.json()["error"]["code"] == "rate_limited" and int(r.headers["retry-after"]) >= 1
        assert r.headers["x-content-type-options"] == "nosniff"
        assert c.get("/health").status_code == 200 and c.get("/ready").status_code == 200   # probes are exempt


def test_login_is_throttled_so_passwords_cannot_be_guessed_quickly(api):
    with api(login_rate_limit_per_minute=3, **AUTH) as (c, _):
        assert [_login(c, "guess").status_code for _ in range(3)] == [401, 401, 401]
        locked = _login(c, PASSWORD)                      # even the right password waits
        assert locked.status_code == 429 and "retry-after" in locked.headers


def test_chat_and_upload_have_their_own_limits(api):
    with api(chat_rate_limit_per_minute=2, upload_rate_limit_per_minute=2) as (c, _):
        assert [upload_text(c, f"{i}.txt", f"unique words number {i}").status_code for i in range(3)] == [201, 201, 429]
        assert [c.post("/api/v1/chat", json={"message": "hi"}).status_code for _ in range(3)] == [200, 200, 429]
        assert c.post("/api/v1/chat/stream", json={"message": "hi"}).status_code == 429
        assert c.post("/api/v1/knowledge/search", json={"query": "hi"}).status_code == 429   # shares the chat budget
        assert c.get("/api/v1/documents").status_code == 200                                # reads are not chat-limited


# ------------------------------------------------------------------ CORS
ALLOWED = "http://localhost:8501"


def test_cors_allows_only_listed_origins_and_never_credentials(client):
    ok = client.get("/api/v1/auth/status", headers={"Origin": ALLOWED})
    assert ok.headers["access-control-allow-origin"] == ALLOWED
    assert "access-control-allow-credentials" not in ok.headers and "x-request-id" in ok.headers["access-control-expose-headers"].lower()
    for origin in ("https://evil.example", "http://localhost:8502", "null", "http://localhost:8501.evil.example"):
        assert "access-control-allow-origin" not in client.get("/api/v1/auth/status", headers={"Origin": origin}).headers


def test_cors_preflight(client):
    headers = {"Origin": ALLOWED, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"}
    ok = client.options("/api/v1/documents", headers=headers)
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == ALLOWED
    assert "POST" in ok.headers["access-control-allow-methods"] and "PUT" not in ok.headers["access-control-allow-methods"]
    assert client.options("/api/v1/documents", headers={**headers, "Origin": "https://evil.example"}).status_code == 400
    assert client.options("/api/v1/documents", headers={**headers, "Access-Control-Request-Headers": "x-evil"}).status_code == 400


def test_error_responses_still_carry_cors_headers_so_the_browser_can_read_them(api):
    with api(rate_limit_per_minute=1, **AUTH) as (c, _):
        first = c.get("/api/v1/knowledge/stats", headers={"Origin": ALLOWED})
        assert first.status_code == 401 and first.headers["access-control-allow-origin"] == ALLOWED
        limited = c.get("/api/v1/knowledge/stats", headers={"Origin": ALLOWED})
        assert limited.status_code == 429 and limited.headers["access-control-allow-origin"] == ALLOWED


def test_cors_can_be_disabled_by_listing_no_origins(api):
    with api(cors_origins="") as (c, _):
        assert "access-control-allow-origin" not in c.get("/health", headers={"Origin": ALLOWED}).headers


# ------------------------------------------------------------------ secrets
def test_secrets_never_leave_in_responses_or_logs(api, capfd):
    def leaky(system, messages):
        raise RuntimeError(f"401 from provider: invalid api key {LLM_KEY} for {PASSWORD}")

    with api(llm=FakeLLM(leaky), **AUTH) as (c, _):
        token = _login(c).json()["access_token"]
        _login(c, "wrong-password-attempt")
        h = _bearer(token)
        upload_text(c, "refunds.txt", REFUND, headers=h)
        responses = [
            c.post("/api/v1/chat", json={"message": "refund within thirty days"}, headers=h),
            c.get("/api/v1/system/info", headers=h), c.get("/openapi.json"), c.get("/api/v1/documents", headers=h),
            c.get("/api/v1/knowledge/stats", headers={"Authorization": "Bearer " + token + "x"}),
        ]
        with c.stream("POST", "/api/v1/chat/stream", json={"message": "refund within thirty days"}, headers=h) as s:
            streamed = "".join(s.iter_lines())
        everything = streamed + "".join(r.text + json.dumps(dict(r.headers)) for r in responses)
        for secret in (LLM_KEY, PASSWORD, JWT_SECRET, "test-embedding-key-123456", token):
            assert secret not in everything
        logs = capfd.readouterr().err
        for secret in (LLM_KEY, PASSWORD, JWT_SECRET, "test-embedding-key-123456", token, "wrong-password-attempt"):
            assert secret not in logs, secret
        assert "LLM request failed" in logs or "LLM stream failed" in logs   # the failure *was* logged, just redacted
        assert "Failed login attempt" in logs


def test_json_log_formatter_redacts_secrets_with_special_characters():
    secret = 'pa"ss\\word-123'
    formatter = JsonRedactingFormatter([secret])
    try:
        raise RuntimeError(f"bad credential {secret}")
    except RuntimeError:
        import sys
        record = logging.LogRecord("t", logging.ERROR, __file__, 1, "key=%s", (secret,), sys.exc_info())
    record.fields = {"detail": f"x {secret} y", "status": 500}
    out = formatter.format(record)
    data = json.loads(out)
    assert secret not in out and secret.replace("\\", "\\\\").replace('"', '\\"') not in out
    assert data["message"] == "key=***" and data["detail"] == "x *** y" and data["status"] == 500 and "***" in data["exception"]


def test_access_logs_are_structured_and_carry_the_request_id_but_no_query_strings(api, capfd):
    with api() as (client, _):  # started inside the test so the log handler writes to this test's capture
        client.get("/api/v1/knowledge/stats?token=super-secret-query", headers={"X-Request-ID": "trace-0001-abcdef"})
    lines = [json.loads(line) for line in capfd.readouterr().err.splitlines() if line.startswith("{")]
    access = [line for line in lines if line["logger"] == "backend.access"][-1]
    assert access["request_id"] == "trace-0001-abcdef" and access["path"] == "/api/v1/knowledge/stats"
    assert access["status"] == 200 and access["method"] == "GET" and access["duration_ms"] >= 0
    assert "super-secret-query" not in json.dumps(lines)
