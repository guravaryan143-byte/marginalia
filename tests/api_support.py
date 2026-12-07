"""Helpers for the FastAPI tests. External AI services are always the fakes from tests/fakes.py."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings

LLM_KEY = "test-llm-key-123456"
EMBEDDING_KEY = "test-embedding-key-123456"
PASSWORD = "correct horse battery staple"
JWT_SECRET = "j" * 48
REFUND = "Customers may request a refund within thirty days of purchase."
SHIPPING = "Standard shipping is free for orders above fifty dollars."


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path}/api.db",
        upload_dir=tmp_path / "uploads",
        llm_api_key=LLM_KEY,
        embedding_api_key=EMBEDDING_KEY,
        embedding_dim=512,
        chunk_size=300,
        chunk_overlap=50,
        top_k=3,
        similarity_threshold=0.1,
        rerank="none",
        condense_followups=False,
        rate_limit_per_minute=0,  # off unless a test turns it on
        login_rate_limit_per_minute=0,
        chat_rate_limit_per_minute=0,
        upload_rate_limit_per_minute=0,
    )
    values.update(overrides)
    return Settings(**values)


def parse_sse(lines) -> list[tuple[str, dict]]:
    """Parse text/event-stream lines into [(event, data), ...]."""
    events, name, data = [], None, []
    for line in lines:
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data.append(line.split(":", 1)[1].strip())
        elif line == "" and name is not None:
            events.append((name, json.loads("".join(data))))
            name, data = None, []
    return events


def upload_text(client, name: str, text: str, headers: dict | None = None):
    return client.post(
        "/api/v1/documents", files={"file": (name, text.encode(), "text/plain")}, headers=headers or {}
    )
