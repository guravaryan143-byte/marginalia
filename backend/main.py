"""FastAPI application factory.

Run:  python -m uvicorn backend.main:create_app --factory --host 127.0.0.1 --port 8100
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from starlette.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import configure_logging
from app.services.container import build_container
from backend import API_PREFIX, __version__
from backend.core.config import validate_startup
from backend.core.security import SlidingWindowLimiter
from backend.errors import install_error_handlers
from backend.middleware import BodySizeLimitMiddleware, RateLimitMiddleware, RequestContextMiddleware
from backend.routers import auth, chat, conversations, documents, health, knowledge, system

log = logging.getLogger("backend")

DEFAULT_BODY_LIMIT = 256 * 1024          # JSON bodies (chat, login, search)
MULTIPART_OVERHEAD = 1024 * 1024         # boundaries and headers around an uploaded file

TAGS = [
    {"name": "health", "description": "Liveness and readiness probes."},
    {"name": "auth", "description": "Workspace password to short-lived bearer token."},
    {"name": "documents", "description": "Upload, list, inspect and delete documents."},
    {"name": "conversations", "description": "Saved conversations and their messages."},
    {"name": "chat", "description": "Ask questions; answers cite the passages they used."},
    {"name": "knowledge", "description": "Knowledge-base statistics and direct passage search."},
    {"name": "system", "description": "Non-secret runtime configuration."},
]


def create_app(settings: Settings | None = None, providers=None) -> FastAPI:
    """Build the app. ``providers`` lets tests inject fake LLM/embedding clients."""
    settings = settings or get_settings()
    startup_warnings = validate_startup(settings)  # raises ConfigurationError when unsafe

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level, settings.secret_values(), json_logs=True)
        for warning in startup_warnings:
            log.warning(warning)
        try:
            container = build_container(settings, providers)
        except AppError as exc:
            log.error("Start-up failed: %s", exc.user_message)
            raise
        app.state.container = container
        log.info("API ready", extra={"fields": {
            "version": __version__, "database": "postgresql" if settings.is_postgres else "sqlite",
            "auth_required": settings.auth_required,
        }})
        try:
            yield
        finally:
            app.state.container = None
            try:
                container.session_factory.kw["bind"].dispose()  # type: ignore[attr-defined]
            except Exception:  # shutting down: report, never raise
                log.exception("Could not dispose the database engine cleanly")
            log.info("API stopped")

    docs = settings.api_docs_enabled
    app = FastAPI(
        title=f"{settings.app_name} API", version=__version__, lifespan=lifespan, openapi_tags=TAGS,
        description="Secure document Q&A: upload documents, then ask questions answered with citations.",
        docs_url="/docs" if docs else None, redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.settings = settings
    app.state.container = None
    app.state.limiters = {
        "login": SlidingWindowLimiter(settings.login_rate_limit_per_minute),
        "chat": SlidingWindowLimiter(settings.chat_rate_limit_per_minute),
        "upload": SlidingWindowLimiter(settings.upload_rate_limit_per_minute),
    }

    install_error_handlers(app)

    api = APIRouter(prefix=API_PREFIX)
    for module in (health, auth, documents, conversations, chat, knowledge, system):
        api.include_router(module.router)
    app.include_router(api)
    app.include_router(health.router, include_in_schema=False)  # /health and /ready for load balancers

    # add_middleware: the last one added is the outermost.
    app.add_middleware(RateLimitMiddleware, limiter=SlidingWindowLimiter(settings.rate_limit_per_minute))
    app.add_middleware(
        BodySizeLimitMiddleware, default_limit=DEFAULT_BODY_LIMIT,
        rules={("POST", f"{API_PREFIX}/documents"): settings.max_upload_bytes + MULTIPART_OVERHEAD},
    )
    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"], max_age=600,
        )
    app.add_middleware(RequestContextMiddleware)
    return app
