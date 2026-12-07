"""Logging that redacts configured secrets from every record, including tracebacks."""

from __future__ import annotations

import contextvars
import json
import logging
from collections.abc import Iterable
from datetime import datetime, timezone

from sqlalchemy.engine import make_url

REDACTED = "***"

#: Set by the API's request middleware so every log line of a request carries the same id.
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class RedactingFormatter(logging.Formatter):
    def __init__(self, secrets: Iterable[str], fmt: str | None = None):
        super().__init__(fmt or "%(asctime)s %(levelname)s %(name)s: %(message)s")
        self._secrets = sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True)

    def redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return text

    def format(self, record: logging.LogRecord) -> str:
        return self.redact(super().format(record))


class JsonRedactingFormatter(RedactingFormatter):
    """One JSON object per line. Secrets are redacted in each string *before* encoding, so a secret
    containing quotes or backslashes cannot slip through as an escaped sequence."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", request_id_var.get()),
            "message": self.redact(record.getMessage()),
        }
        for key, value in (getattr(record, "fields", None) or {}).items():
            payload[key] = self.redact(value) if isinstance(value, str) else value
        if record.exc_info:
            payload["exception"] = self.redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str, secrets: Iterable[str] = (), *, json_logs: bool = False) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        if getattr(handler, "_marginalia", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler._marginalia = True  # type: ignore[attr-defined]
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonRedactingFormatter(secrets) if json_logs else RedactingFormatter(secrets))
    root.addHandler(handler)
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "anthropic", "urllib3", "alembic.runtime.migration"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def redact_database_url(url: str) -> str:
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return "(unparseable)"
