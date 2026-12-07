from __future__ import annotations

from app.config import Settings
from app.core.errors import ConfigurationError
from app.embeddings.base import BaseEmbedder


class FastEmbedEmbedder(BaseEmbedder):
    """Local ONNX embeddings (no API key). Requires ``pip install fastembed``."""

    def __init__(self, settings: Settings, model=None):
        super().__init__(settings.embedding_dim, settings.embedding_batch_size)
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise ConfigurationError(
                    "fastembed not installed",
                    user_message="EMBEDDING_PROVIDER=fastembed needs `pip install fastembed`.",
                ) from exc
            model = TextEmbedding(model_name=settings.embedding_model)
        self._model = model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]
