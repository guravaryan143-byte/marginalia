from __future__ import annotations

from app.config import Settings
from app.core.errors import ConfigurationError
from app.embeddings.base import BaseEmbedder


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI or any OpenAI-compatible embeddings endpoint (set EMBEDDING_BASE_URL)."""

    def __init__(self, settings: Settings, client=None):
        super().__init__(settings.embedding_dim, settings.embedding_batch_size)
        self.model = settings.embedding_model
        if client is None:
            key = settings.effective_embedding_api_key
            if key is None:
                raise ConfigurationError(
                    "EMBEDDING_API_KEY missing",
                    user_message="Embedding service is not configured: set EMBEDDING_API_KEY.",
                )
            from openai import OpenAI

            client = OpenAI(
                api_key=key.get_secret_value(),
                base_url=settings.embedding_base_url,
                timeout=settings.llm_timeout_seconds,
                max_retries=2,
            )
        self._client = client
        # Only the text-embedding-3 family accepts a ``dimensions`` argument.
        self._send_dimensions = self.model.startswith("text-embedding-3")

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        kwargs = {"model": self.model, "input": texts}
        if self._send_dimensions:
            kwargs["dimensions"] = self.dim
        response = self._client.embeddings.create(**kwargs)
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
