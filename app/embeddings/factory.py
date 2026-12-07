from __future__ import annotations

from app.config import Settings
from app.embeddings.base import Embedder


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "fastembed":
        from app.embeddings.fastembed_embedder import FastEmbedEmbedder

        return FastEmbedEmbedder(settings)
    from app.embeddings.openai_embedder import OpenAIEmbedder

    return OpenAIEmbedder(settings)
