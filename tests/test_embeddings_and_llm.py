import logging
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.core.errors import ConfigurationError, EmbeddingError, LLMError
from app.embeddings.factory import create_embedder
from app.embeddings.openai_embedder import OpenAIEmbedder
from app.llm.anthropic_provider import AnthropicLLM
from app.llm.base import ChatMessage
from app.llm.factory import create_llm
from app.llm.openai_provider import OpenAILLM
from tests.fakes import FakeEmbedder, FakeLLM

MESSAGES = [ChatMessage("user", "hi")]


# ---------------- embeddings ----------------
def test_embedder_batches_requests():
    embedder = FakeEmbedder(dim=32, batch_size=2)
    vectors = embedder.embed_documents(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5 and [len(b) for b in embedder.batches] == [2, 2, 1]


def test_wrong_dimension_is_reported_with_guidance():
    class WrongSize(FakeEmbedder):
        def _embed_batch(self, texts):
            return [[0.1] * 4 for _ in texts]  # model returns 4 numbers, configuration says 8

    with pytest.raises(EmbeddingError) as caught:
        WrongSize(dim=8).embed_query("hello")
    assert "EMBEDDING_DIM" in caught.value.user_message


def test_provider_errors_are_wrapped_and_secret_free(caplog):
    class Broken(FakeEmbedder):
        def _embed_batch(self, texts):
            raise RuntimeError("401 for key sk-leaky-123456")

    with caplog.at_level(logging.ERROR), pytest.raises(EmbeddingError) as caught:
        Broken(8).embed_documents(["x"])
    assert "sk-leaky" not in caught.value.user_message and "sk-leaky" not in str(caught.value)


class _EmbeddingsClient:
    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        items = [SimpleNamespace(index=i, embedding=[float(i)] * 4) for i in range(len(kwargs["input"]))]
        return SimpleNamespace(data=list(reversed(items)))  # out of order on purpose


def test_openai_embedder_orders_results_and_sends_dimensions():
    client = _EmbeddingsClient()
    settings = Settings(_env_file=None, embedding_dim=4, embedding_model="text-embedding-3-small")
    vectors = OpenAIEmbedder(settings, client=client).embed_documents(["a", "b", "c"])
    assert [v[0] for v in vectors] == [0.0, 1.0, 2.0]
    assert client.calls[0]["dimensions"] == 4


def test_openai_embedder_omits_dimensions_for_other_models():
    client = _EmbeddingsClient()
    settings = Settings(_env_file=None, embedding_dim=4, embedding_model="nomic-embed-text")
    OpenAIEmbedder(settings, client=client).embed_query("x")
    assert "dimensions" not in client.calls[0]


def test_missing_embedding_key_is_a_configuration_error():
    with pytest.raises(ConfigurationError) as caught:
        create_embedder(Settings(_env_file=None))
    assert "EMBEDDING_API_KEY" in caught.value.user_message


# ---------------- LLM ----------------
def test_stream_yields_tokens_as_they_arrive():
    llm = FakeLLM("one two three")
    assert list(llm.stream("sys", MESSAGES)) == ["one ", "two ", "three"]


def test_streaming_disabled_falls_back_to_one_block():
    llm = FakeLLM("one two three", streaming=False)
    assert list(llm.stream("sys", MESSAGES)) == ["one two three"]


def test_llm_failures_become_llm_errors(caplog):
    def boom(system, messages):
        raise ConnectionError("network down")

    with pytest.raises(LLMError):
        list(FakeLLM(boom).stream("s", MESSAGES))
    with pytest.raises(LLMError):
        FakeLLM(boom).generate("s", MESSAGES)


def test_empty_completion_is_an_error():
    with pytest.raises(LLMError):
        FakeLLM("   ").generate("s", MESSAGES)


class _ChatClient:
    def __init__(self, text="Hello there"):
        self.calls = []
        self.text = text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["stream"]:
            return iter(
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))])
                for piece in ["Hel", "lo", None]
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))])


def test_openai_provider_streams_and_maps_parameters():
    client = _ChatClient()
    llm = OpenAILLM(Settings(_env_file=None, llm_provider="openai", llm_max_tokens=77, llm_temperature=0.5), client=client)
    assert "".join(llm.stream("sys", MESSAGES)) == "Hello"
    call = client.calls[0]
    assert call["stream"] is True and call["max_completion_tokens"] == 77 and call["temperature"] == 0.5
    assert call["messages"][0] == {"role": "system", "content": "sys"}


def test_openai_compatible_servers_get_max_tokens_and_optional_temperature():
    client = _ChatClient()
    settings = Settings(_env_file=None, llm_provider="openai", llm_base_url="http://localhost:11434/v1", llm_temperature="")
    OpenAILLM(settings, client=client).generate("sys", MESSAGES)
    assert "max_tokens" in client.calls[0] and "temperature" not in client.calls[0]


class _AnthropicClient:
    def __init__(self):
        self.calls = []
        self.messages = SimpleNamespace(stream=self._stream, create=self._create)

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        class Ctx:
            text_stream = iter(["Bon", "jour"])
            def __enter__(self_inner): return self_inner
            def __exit__(self_inner, *a): return False
        return Ctx()

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Bonjour")])


def test_anthropic_provider_streams_without_unsupported_parameters():
    client = _AnthropicClient()
    llm = AnthropicLLM(Settings(_env_file=None, llm_temperature=0.9), client=client)
    assert "".join(llm.stream("sys", MESSAGES)) == "Bonjour"
    assert "temperature" not in client.calls[0] and client.calls[0]["system"] == "sys"
    assert llm.generate("sys", MESSAGES) == "Bonjour"


def test_missing_llm_key_is_a_configuration_error():
    with pytest.raises(ConfigurationError) as caught:
        create_llm(Settings(_env_file=None))
    assert "LLM_API_KEY" in caught.value.user_message


# ---------------- fastembed (local provider) ----------------
def test_fastembed_embedder_wraps_a_local_model():
    import numpy as np
    from app.embeddings.fastembed_embedder import FastEmbedEmbedder

    class LocalModel:
        def embed(self, texts):
            return (np.full(4, float(len(t)), dtype=np.float32) for t in texts)

    settings = Settings(_env_file=None, embedding_provider="fastembed", embedding_dim=4)
    vectors = FastEmbedEmbedder(settings, model=LocalModel()).embed_documents(["ab", "abcd"])
    assert vectors == [[2.0] * 4, [4.0] * 4]


def test_fastembed_without_the_package_explains_how_to_install(monkeypatch):
    import builtins
    from app.embeddings.fastembed_embedder import FastEmbedEmbedder

    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "fastembed" else real_import(name, *a, **k))
    with pytest.raises(ConfigurationError) as caught:
        FastEmbedEmbedder(Settings(_env_file=None, embedding_provider="fastembed"))
    assert "pip install fastembed" in caught.value.user_message
