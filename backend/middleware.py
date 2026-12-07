"""Pure-ASGI middleware (so streaming responses are never buffered).

Order, outermost first: RequestContext -> CORS -> BodySizeLimit -> RateLimit -> routes.
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import request_id_var
from backend.core.security import SlidingWindowLimiter
from backend.errors import PayloadTooLarge, envelope

access_log = logging.getLogger("backend.access")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_\-]{8,64}$")

_API_CSP = "default-src 'none'; frame-ancestors 'none'"
# Swagger UI / ReDoc load their assets from jsDelivr and run an inline bootstrap script.
_DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; worker-src blob:; frame-ancestors 'none'"
)
_DOC_PATHS = ("/docs", "/redoc")


def client_ip(scope: Scope) -> str:
    client = scope.get("client")
    return client[0] if client else "unknown"


class RequestContextMiddleware:
    """Request id, structured access log, security headers, and a last-resort 500 handler."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = Headers(scope=scope).get("x-request-id", "")
        request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        path = scope["path"]
        https = scope.get("scheme") == "https"
        started = time.perf_counter()
        state = {"status": 500, "sent": False}

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                state["status"], state["sent"] = message["status"], True
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                headers["Cross-Origin-Resource-Policy"] = "same-site"
                headers["Content-Security-Policy"] = _DOCS_CSP if path.startswith(_DOC_PATHS) else _API_CSP
                if not path.startswith(_DOC_PATHS):
                    headers.setdefault("Cache-Control", "no-store")
                if https:
                    headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        except Exception:
            access_log.exception("Unhandled error on %s %s", scope["method"], path)
            if not state["sent"]:
                response = JSONResponse(
                    envelope("internal_error", "Something went wrong. Please try again."), status_code=500
                )
                await response(scope, receive, send_with_headers)
        finally:
            access_log.info(
                "%s %s -> %s", scope["method"], path, state["status"],
                extra={"fields": {
                    "method": scope["method"], "path": path, "status": state["status"],
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "client": client_ip(scope),
                }},
            )
            request_id_var.reset(token)


class BodySizeLimitMiddleware:
    """Reject oversized bodies early (Content-Length) and while streaming (chunked uploads)."""

    def __init__(self, app: ASGIApp, *, default_limit: int, rules: dict[tuple[str, str], int] | None = None):
        self.app = app
        self.default_limit = default_limit
        self.rules = rules or {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.rules.get((scope["method"], scope["path"].rstrip("/")), self.default_limit)
        declared = Headers(scope=scope).get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            response = JSONResponse(envelope("payload_too_large", "The request body is too large."), status_code=413)
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise PayloadTooLarge()
            return message

        await self.app(scope, limited_receive, send)


class RateLimitMiddleware:
    """Per-client-IP limit on every /api/ request. CORS preflights are answered before this runs."""

    def __init__(self, app: ASGIApp, *, limiter: SlidingWindowLimiter, prefix: str = "/api/"):
        self.app = app
        self.limiter = limiter
        self.prefix = prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith(self.prefix) and scope["method"] != "OPTIONS":
            allowed, retry_after = self.limiter.hit(client_ip(scope))
            if not allowed:
                response = JSONResponse(
                    envelope("rate_limited", "Too many requests. Please wait a moment and try again."),
                    status_code=429, headers={"Retry-After": str(retry_after)},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
