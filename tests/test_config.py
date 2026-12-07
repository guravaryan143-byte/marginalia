import pytest

from app.config import Settings, load_settings
from app.config.frontend import FrontendSettings
from app.core.errors import ConfigurationError


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no stray .env
    for name in list(__import__("os").environ):
        if name.split("_")[0] in {"LLM", "EMBEDDING", "CHUNK", "DATABASE", "TOP", "SIMILARITY", "APP"}:
            monkeypatch.delenv(name, raising=False)


def test_defaults_load():
    settings = load_settings()
    assert settings.chunk_size == 1000 and settings.chunk_overlap == 150
    assert settings.database_url.startswith("sqlite")
    assert settings.api_base_url == "http://127.0.0.1:8100"
    assert FrontendSettings(_env_file=None).api_base_url == settings.api_base_url


def test_environment_values_are_read(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")
    monkeypatch.setenv("TOP_K", "9")
    monkeypatch.setenv("LLM_API_KEY", "sk-abcdef123456")
    settings = load_settings()
    assert (settings.llm_provider, settings.llm_model, settings.top_k) == ("openai", "gpt-test", 9)
    assert settings.llm_api_key.get_secret_value() == "sk-abcdef123456"


def test_missing_keys_are_reported_without_crashing():
    problems = load_settings().runtime_problems()
    assert any("LLM_API_KEY" in p for p in problems)
    assert any("EMBEDDING_API_KEY" in p for p in problems)


def test_fastembed_needs_no_embedding_key(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")
    assert load_settings().embedding_problem() is None


def test_openai_llm_key_doubles_as_embedding_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-abcdef123456")
    assert load_settings().embedding_problem() is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("CHUNK_OVERLAP", "5000"),
        ("CHUNK_SIZE", "10"),
        ("SIMILARITY_THRESHOLD", "1.5"),
        ("TOP_K", "0"),
        ("DATABASE_URL", "mysql://nope"),
        ("LLM_PROVIDER", "not-a-provider"),
        ("LLM_TEMPERATURE", "9"),
    ],
)
def test_invalid_values_raise_a_friendly_error(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as caught:
        load_settings()
    assert "Invalid configuration" in caught.value.user_message


def test_blank_optional_values_become_none(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "  ")
    monkeypatch.setenv("LLM_TEMPERATURE", "")
    settings = load_settings()
    assert settings.llm_api_key is None and settings.llm_temperature is None


def test_postgres_urls_use_the_psycopg_driver():
    assert Settings(_env_file=None, database_url="postgres://u:p@h/db").database_url == "postgresql+psycopg://u:p@h/db"


def test_secrets_never_appear_in_repr_and_are_listed_for_redaction():
    settings = Settings(_env_file=None, llm_api_key="sk-secret-value-1", app_password="hunter2-pass",
                        database_url="postgresql://u:dbpass-123@h/db")
    assert "sk-secret-value-1" not in repr(settings) and "hunter2-pass" not in repr(settings)
    assert {"sk-secret-value-1", "hunter2-pass", "dbpass-123"} <= set(settings.secret_values())
