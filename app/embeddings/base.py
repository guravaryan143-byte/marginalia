from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Protocol

from app.core.errors import EmbeddingError

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class BaseEmbedder(ABC):
    """Batching, dimension checks and error wrapping shared by every provider."""

    def __init__(self, dim: int, batch_size: int):
        self.dim = dim
        self.batch_size = batch_size

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._safe_batch(texts[start:start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._safe_batch([text])[0]

    def _safe_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            vectors = self._embed_batch(batch)
        except EmbeddingError:
            raise
        except Exception as exc:
            log.error("Embedding request failed: %s", exc.__class__.__name__, exc_info=True)
            raise EmbeddingError(exc.__class__.__name__) from exc
        if len(vectors) != len(batch):
            raise EmbeddingError(f"Expected {len(batch)} vectors, got {len(vectors)}")
        for vector in vectors:
            if len(vector) != self.dim:
                raise EmbeddingError(
                    f"Vector has {len(vector)} dimensions but EMBEDDING_DIM is {self.dim}",
                    user_message=(
                        "The embedding model returned a different vector size than EMBEDDING_DIM. "
                        "Update EMBEDDING_DIM and re-create the database schema."
                    ),
                )
        return vectors
