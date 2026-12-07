from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.database.engine import check_connection
from app.database.migrate import current_revision, head_revision
from backend import __version__
from backend.dependencies import get_engine
from backend.schemas.system import LiveOut, ReadyOut

log = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", response_model=LiveOut, summary="Liveness probe")
def health() -> LiveOut:
    """The process is up. Does not touch the database."""
    return LiveOut(status="ok", version=__version__)


@router.get(
    "/ready", response_model=ReadyOut, responses={503: {"model": ReadyOut}}, summary="Readiness probe"
)
def ready(request: Request):
    """Ready to serve: database reachable and schema at the latest Alembic revision."""
    container = getattr(request.app.state, "container", None)
    checks = {"database": "fail", "schema": "fail"}
    if container is not None:
        try:
            engine = get_engine(container)
            check_connection(engine)
            checks["database"] = "ok"
            if current_revision(engine) == head_revision(container.settings):
                checks["schema"] = "ok"
        except Exception as exc:  # readiness must report, never raise
            log.warning("Readiness check failed: %s", exc.__class__.__name__)
    healthy = all(value == "ok" for value in checks.values())
    body = ReadyOut(status="ready" if healthy else "unavailable", checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if healthy else 503)
