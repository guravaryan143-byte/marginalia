"""Programmatic Alembic access: ``python -m app.database.migrate [upgrade|current|history]``."""

from __future__ import annotations

import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_settings
from app.core.errors import DatabaseUnavailableError

ROOT = Path(__file__).resolve().parents[2]


# Indexes created by raw SQL in a migration because the ORM cannot describe them (pgvector HNSW).
# Alembic's autogenerate must not propose dropping them just because the models do not declare them.
MANAGED_BY_HAND = frozenset({"ix_document_chunks_embedding_hnsw"})


def include_object(obj, name, type_, reflected, compare_to) -> bool:
    """Alembic hook: ignore objects that are managed by hand-written SQL in the migrations."""
    return not (type_ == "index" and name in MANAGED_BY_HAND)


def build_alembic_config(settings: Settings) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["database_url"] = settings.database_url
    config.attributes["embedding_dim"] = settings.embedding_dim
    return config


def upgrade_to_head(settings: Settings) -> None:
    """Apply migrations for the application. Failures become DatabaseUnavailableError with a message an
    operator can act on (the CLI, ``main``, deliberately lets the full error through instead)."""
    try:
        command.upgrade(build_alembic_config(settings), "head")
    except SQLAlchemyError as exc:
        detail = str(getattr(exc, "orig", exc)).lower()
        if "permission denied" in detail and "extension" in detail:
            message = (
                "The database user may not create the pgvector extension. Ask a database administrator to run "
                "`CREATE EXTENSION vector;` once in this database, then start again."
            )
        else:
            message = (
                "The database schema could not be upgraded. Check DATABASE_URL and the server log, "
                "then run `python -m app.database.migrate` to see the full error."
            )
        raise DatabaseUnavailableError(f"Migration failed: {exc.__class__.__name__}", user_message=message) from exc


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def head_revision(settings: Settings) -> str | None:
    return ScriptDirectory.from_config(build_alembic_config(settings)).get_current_head()


def main(argv: list[str]) -> int:
    settings = get_settings()
    action = argv[0] if argv else "upgrade"
    config = build_alembic_config(settings)
    if action == "upgrade":
        command.upgrade(config, "head")
    elif action == "current":
        command.current(config, verbose=True)
    elif action == "history":
        command.history(config)
    else:
        print("usage: python -m app.database.migrate [upgrade|current|history]")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
