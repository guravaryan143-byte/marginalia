from __future__ import annotations

import pytest

from app.config import Settings
from app.services.container import build_container
from tests.fakes import FakeEmbedder, FakeLLM, Providers


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path}/test.db",
        upload_dir=tmp_path / "uploads",
        llm_api_key="test-llm-key-123456",
        embedding_api_key="test-embedding-key-123456",
        embedding_dim=512,
        chunk_size=300,
        chunk_overlap=50,
        top_k=3,
        similarity_threshold=0.1,
        rerank="none",
        condense_followups=False,
    )


@pytest.fixture
def providers() -> Providers:
    return Providers(FakeEmbedder(512), FakeLLM("Answer."))


@pytest.fixture
def container(settings, providers):
    return build_container(settings, providers)


# ---------------------------------------------------------------- FastAPI backend
from contextlib import contextmanager  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import create_app  # noqa: E402
from tests.api_support import make_settings  # noqa: E402


@pytest.fixture
def api(tmp_path):
    """Factory: ``with api(app_password=...) as (client, providers):`` - a real app, fake AI services."""
    created = []

    @contextmanager
    def factory(llm=None, embedder=None, **overrides):
        settings = make_settings(tmp_path, **overrides)
        providers = Providers(embedder or FakeEmbedder(512), llm or FakeLLM("Answer."))
        app = create_app(settings, providers)
        with TestClient(app) as client:
            client.providers, client.settings, client.app_ref = providers, settings, app
            yield client, providers
        created.append(app)

    return factory


@pytest.fixture
def client(api):
    with api() as (c, _):
        yield c
