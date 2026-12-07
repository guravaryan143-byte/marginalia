"""One error envelope for every failure: {"error": {"code", "message", "request_id"}}.

Messages come from ``AppError.user_message`` (already safe to show). Technical detail such as
exception text, SQL or stack traces goes to the server log only.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.errors import (
    AppError, AuthenticationError, ConfigurationError, DatabaseUnavailableError, EmbeddingError,
    ExtractionError, FileTooLargeError, InvalidFilenameError, LLMError, NotFoundError, RateLimitError,
    RetrievalError, UnsupportedFileError, UploadError,
)
from app.core.logging import request_id_var

log = logging.getLogger("backend.errors")

# (HTTP status, machine-readable code); the most specific class in the MRO wins.
ERROR_MAP: list[tuple[type[AppError], int, str]] = [
    (AuthenticationError, 401, "unauthorized"),
    (RateLimitError, 429, "rate_limited"),
    (NotFoundError, 404, "not_found"),
    (InvalidFilenameError, 400, "invalid_filename"),
    (UnsupportedFileError, 415, "unsupported_file"),
    (FileTooLargeError, 413, "file_too_large"),
    (UploadError, 400, "upload_error"),
    (ExtractionError, 422, "extraction_failed"),
    (ConfigurationError, 503, "not_configured"),
    (DatabaseUnavailableError, 503, "database_unavailable"),
    (EmbeddingError, 502, "embedding_failed"),
    (RetrievalError, 502, "retrieval_failed"),
    (LLMError, 502, "llm_failed"),
]
_HTTP_CODES = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found",
               405: "method_not_allowed", 413: "payload_too_large", 415: "unsupported_media_type",
               422: "validation_error", 429: "rate_limited"}


class PayloadTooLarge(StarletteHTTPException):
    """Raised while reading a body that exceeds its limit. An HTTPException so FastAPI's body parsing
    re-raises it instead of turning it into a generic 400."""

    def __init__(self) -> None:
        super().__init__(status_code=413, detail="The request body is too large.")


def classify(exc: AppError) -> tuple[int, str]:
    for cls, status, code in ERROR_MAP:
        if isinstance(exc, cls):
            return status, code
    return 500, "internal_error"


def envelope(code: str, message: str, details: list[dict] | None = None) -> dict:
    body: dict = {"code": code, "message": message, "request_id": request_id_var.get()}
    if details:
        body["details"] = details
    return {"error": body}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        status, code = classify(exc)
        if status >= 500:
            log.error("%s on %s %s: %s", type(exc).__name__, request.method, request.url.path, exc)
        headers: dict[str, str] = {}
        if isinstance(exc, RateLimitError):
            headers["Retry-After"] = str(exc.retry_after)
        if isinstance(exc, AuthenticationError):
            headers["WWW-Authenticate"] = "Bearer"
        return JSONResponse(envelope(code, exc.user_message), status_code=status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Only location, message and type: never echo the submitted values back.
        details = [
            {"loc": [str(p) for p in err.get("loc", ())], "msg": err.get("msg", ""), "type": err.get("type", "")}
            for err in exc.errors()
        ]
        return JSONResponse(
            envelope("validation_error", "The request is not valid.", details), status_code=422
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "The request could not be processed."
        return JSONResponse(
            envelope(_HTTP_CODES.get(exc.status_code, "http_error"), message),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )
