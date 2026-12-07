"""Test doubles for the external services (embedding API, LLM API). Used only by tests."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator

import numpy as np

from app.embeddings.base import BaseEmbedder
from app.llm.base import ChatMessage, LLMService


class FakeEmbedder(BaseEmbedder):
    """Deterministic bag-of-words vectors: texts that share words are close in cosine space.

    Each distinct word gets its own dimension, so unrelated words never collide.
    """

    def __init__(self, dim: int = 512, batch_size: int = 16):
        super().__init__(dim, batch_size)
        self.batches: list[list[str]] = []
        self._vocabulary: dict[str, int] = {}

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [self._vector(t) for t in texts]

    def _slot(self, word: str) -> int:
        if word not in self._vocabulary:
            if len(self._vocabulary) >= self.dim:
                raise RuntimeError("FakeEmbedder vocabulary exhausted; raise dim")
            self._vocabulary[word] = len(self._vocabulary)
        return self._vocabulary[word]

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vec[self._slot(word)] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()


class FakeLLM(LLMService):
    """Scripted LLM. ``reply`` receives (system, messages) and returns the full answer text."""

    def __init__(self, reply: Callable[[str, list[ChatMessage]], str] | str = "ok", streaming: bool = True):
        super().__init__(streaming)
        self._reply = reply if callable(reply) else (lambda system, messages: reply)
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    def _text(self, system, messages) -> str:
        self.calls.append((system, list(messages)))
        return self._reply(system, messages)

    def _generate(self, system, messages) -> str:
        return self._text(system, messages)

    def _stream(self, system, messages) -> Iterator[str]:
        text = self._text(system, messages)
        for part in re.findall(r"\S+\s*", text):
            yield part


class Providers:
    def __init__(self, embedder, llm):
        self.embedder = embedder
        self.llm = llm
