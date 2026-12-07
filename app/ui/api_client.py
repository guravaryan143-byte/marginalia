"""The one place the Streamlit app talks to the FastAPI backend.

* Every failure becomes an ``ApiError`` (an ``AppError``) whose ``user_message`` is safe to show.
* The bearer token is per browser session, so ``ApiClient`` is cheap and built on every script run;
  the heavy part (the connection pool) is the shared ``http`` object.
* ``http`` may be any object with httpx's ``request``/``stream`` methods: ``httpx.Client`` in production,
  Starlette's in-process ``TestClient`` in tests.
* GET responses used several times per run (stats, document list, system info) are cached for the
  lifetime of this object, i.e. one script run, and dropped after any change.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from app.config.frontend import FrontendSettings
from app.core.errors import AppError

log = logging.getLogger(__name__)
API = "/api/v1"
CONNECT_TIMEOUT = 5.0
CONTENT_TYPES = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown", ".markdown": "text/markdown"}
_BY_STATUS = {
    413: "That is larger than the server accepts.",
    429: "Too many requests. Please wait a moment and try again.",
    502: "The server could not complete the request. Please try again.",
    503: "The service is temporarily unavailable. Please try again shortly.",
    504: "The server took too long to answer. Please try again.",
}


class ApiError(AppError):
    def __init__(self, user_message: str, *, status: int | None = None, code: str | None = None):
        super().__init__(user_message, user_message=user_message)
        self.status, self.code = status, code


class BackendUnavailable(ApiError):
    """The API could not be reached at all (not running, wrong URL, network down)."""


class AuthRequired(ApiError):
    """The token is missing, invalid or expired: the UI must show the sign-in form."""


# ---------------------------------------------------------------- data shapes the pages use
@dataclass(frozen=True)
class DocumentInfo:
    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: str
    error_message: str | None
    page_count: int | None
    chunk_count: int
    created_at: datetime


@dataclass(frozen=True)
class UploadResult:
    document: DocumentInfo
    duplicate: bool


@dataclass(frozen=True)
class KnowledgeStats:
    documents: int
    indexed_documents: int
    chunks: int


@dataclass(frozen=True)
class ConversationSummary:
    id: str
    title: str
    updated_at: datetime
    message_count: int


@dataclass(frozen=True)
class StoredMessage:
    role: str
    content: str
    sources: list[dict]


@dataclass(frozen=True)
class SystemInfo:
    app_name: str
    version: str
    auth_required: bool
    llm_provider: str
    llm_model: str
    llm_streaming: bool
    llm_max_tokens: int
    llm_api_key_configured: bool
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    embedding_api_key_status: str
    database: str
    database_url: str
    max_upload_size_mb: int
    chunk_size: int
    chunk_overlap: int
    rerank: str
    top_k: int
    similarity_threshold: float
    runtime_problems: list[str]
    embedding_problem: str | None


@dataclass(frozen=True)
class StreamEvent:
    name: str  # meta | token | done | error
    data: dict


def _document(raw: dict) -> DocumentInfo:
    return DocumentInfo(
        raw["id"], raw["filename"], raw["file_type"], raw["size_bytes"], raw["status"], raw.get("error_message"),
        raw.get("page_count"), raw.get("chunk_count", 0), datetime.fromisoformat(raw["created_at"]),
    )


def _conversation(raw: dict) -> ConversationSummary:
    return ConversationSummary(raw["id"], raw["title"], datetime.fromisoformat(raw["updated_at"]), raw["message_count"])


def build_http_client(settings: FrontendSettings) -> httpx.Client:
    """The shared connection pool. Per-request timeouts are set by ApiClient."""
    return httpx.Client(
        base_url=settings.api_base_url,
        timeout=httpx.Timeout(settings.api_timeout_seconds, connect=CONNECT_TIMEOUT),
        headers={"User-Agent": "marginalia-ui", "Accept": "application/json"},
        follow_redirects=False,
    )


def parse_sse(lines: Iterator[str]) -> Iterator[StreamEvent]:
    name, data = None, []
    for line in lines:
        if line == "":
            if name is not None:
                try:
                    yield StreamEvent(name, json.loads("".join(data)))
                except json.JSONDecodeError:
                    raise ApiError("The server sent a response that could not be read.") from None
            name, data = None, []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
        # comments (":") and unknown fields are ignored, as the SSE format requires


class ApiClient:
    def __init__(self, http, settings: FrontendSettings, *, token: str | None = None):
        self._http = http
        self._settings = settings
        self._token = token
        self._cache: dict[str, Any] = {}

    # ------------------------------------------------------------ plumbing
    @property
    def base_url(self) -> str:
        return self._settings.api_base_url

    @property
    def has_token(self) -> bool:
        return bool(self._token)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def _timeout(self, seconds: float) -> dict:
        """Per-request timeout kwargs. Only a real httpx.Client takes them (with a short connect timeout);
        in-process test clients have no network to time out."""
        if isinstance(self._http, httpx.Client):
            return {"timeout": httpx.Timeout(seconds, connect=CONNECT_TIMEOUT)}
        return {}

    def _translate(self, exc: Exception) -> ApiError:
        if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
            return BackendUnavailable(
                f"Cannot reach the Marginalia API at {self._settings.api_base_url}. Start it with: "
                "python -m uvicorn backend.main:create_app --factory --host 127.0.0.1 --port 8100"
            )
        if isinstance(exc, httpx.TimeoutException):
            return ApiError("The server took too long to respond. It may still be working; check again in a moment.")
        return BackendUnavailable("The connection to the Marginalia API was interrupted. Please try again.")

    def _error(self, response, *, login: bool = False) -> ApiError:
        status = response.status_code
        try:
            body = response.json()["error"]
            message, code = str(body["message"]), body.get("code")
        except (ValueError, KeyError, TypeError):
            message, code = _BY_STATUS.get(status, "The request could not be completed."), None
        if status == 429 and (wait := response.headers.get("retry-after")):
            message = f"{message.rstrip('.')} (try again in {wait} s)."
        if status == 401 and not login:
            return AuthRequired(message, status=status, code=code)
        return ApiError(message, status=status, code=code)

    def _request(self, method: str, path: str, *, timeout: float | None = None, login: bool = False, **kwargs):
        try:
            response = self._http.request(
                method, API + path, headers=self._headers(),
                **self._timeout(timeout or self._settings.api_timeout_seconds), **kwargs,
            )
        except httpx.HTTPError as exc:
            log.warning("API request %s %s failed: %s", method, path, exc.__class__.__name__)
            raise self._translate(exc) from None
        if response.status_code >= 400:
            raise self._error(response, login=login)
        return response

    def _cached(self, key: str, load):
        if key not in self._cache:
            self._cache[key] = load()
        return self._cache[key]

    def _changed(self) -> None:
        self._cache.clear()

    # ------------------------------------------------------------ auth and health
    def auth_required(self) -> bool:
        return self._cached("auth", lambda: bool(self._request("GET", "/auth/status").json()["auth_required"]))

    def login(self, password: str) -> str:
        return self._request("POST", "/auth/login", json={"password": password}, login=True).json()["access_token"]

    def health(self) -> dict:
        return self._request("GET", "/health").json()

    def ready(self) -> dict:
        """Readiness details. A 503 is an answer (not ready), not an error."""
        try:
            response = self._http.request("GET", API + "/ready", **self._timeout(self._settings.api_timeout_seconds))
            return response.json()
        except httpx.HTTPError as exc:
            raise self._translate(exc) from None
        except ValueError:
            raise ApiError("The server sent a response that could not be read.") from None

    def system_info(self) -> SystemInfo:
        return self._cached("info", lambda: SystemInfo(**{
            f: v for f, v in self._request("GET", "/system/info").json().items() if f in SystemInfo.__dataclass_fields__
        }))

    # ------------------------------------------------------------ documents and knowledge
    def stats(self) -> KnowledgeStats:
        return self._cached("stats", lambda: KnowledgeStats(**self._request("GET", "/knowledge/stats").json()))

    def list_documents(self) -> list[DocumentInfo]:
        return self._cached("docs", lambda: [_document(d) for d in self._request("GET", "/documents").json()["items"]])

    def indexed_documents(self) -> list[DocumentInfo]:
        return [d for d in self.list_documents() if d.status == "indexed"]

    def upload(self, filename: str, data: bytes) -> UploadResult:
        suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        content_type = CONTENT_TYPES.get(suffix, "application/octet-stream")
        try:
            response = self._request(
                "POST", "/documents", files={"file": (filename, data, content_type)},
                timeout=self._settings.api_upload_timeout_seconds,
            )
        finally:
            self._changed()
        body = response.json()
        return UploadResult(_document(body), bool(body.get("duplicate")))

    def delete_document(self, document_id: str) -> None:
        try:
            self._request("DELETE", f"/documents/{document_id}")
        finally:
            self._changed()

    def search(self, query: str, *, document_ids=None, top_k=None, threshold=None) -> list[dict]:
        payload = _without_none({"query": query, "document_ids": document_ids or None, "top_k": top_k, "threshold": threshold})
        return self._request("POST", "/knowledge/search", json=payload).json()["results"]

    # ------------------------------------------------------------ conversations
    def list_conversations(self) -> list[ConversationSummary]:
        return [_conversation(c) for c in self._request("GET", "/conversations").json()["items"]]

    def get_conversation(self, conversation_id: str) -> list[StoredMessage]:
        body = self._request("GET", f"/conversations/{conversation_id}").json()
        return [StoredMessage(m["role"], m["content"], list(m.get("sources") or [])) for m in body["messages"]]

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/conversations/{conversation_id}")
        self._changed()

    # ------------------------------------------------------------ chat
    def stream_chat(self, message: str, *, conversation_id=None, document_ids=None, top_k=None, threshold=None) -> Iterator[StreamEvent]:
        """Yield the server's events. HTTP-level failures (unknown conversation, not configured, rate
        limit) raise ApiError before anything is yielded; failures while generating arrive as an
        ``error`` event."""
        payload = _without_none({
            "message": message, "conversation_id": conversation_id, "document_ids": document_ids or None,
            "top_k": top_k, "threshold": threshold,
        })
        try:
            with self._http.stream(
                "POST", API + "/chat/stream", json=payload, headers=self._headers(),
                **self._timeout(self._settings.api_stream_timeout_seconds),
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._error(response)
                yield from parse_sse(response.iter_lines())
        except httpx.HTTPError as exc:
            log.warning("Chat stream failed: %s", exc.__class__.__name__)
            raise self._translate(exc) from None
        finally:
            self._changed()


def _without_none(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if v is not None}
