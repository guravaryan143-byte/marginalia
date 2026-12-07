from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from app.core.errors import LLMError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str


class LLMService(ABC):
    """Provider-independent text generation. UI and RAG code only see this interface."""

    def __init__(self, streaming_enabled: bool):
        self.streaming_enabled = streaming_enabled

    @abstractmethod
    def _stream(self, system: str, messages: list[ChatMessage]) -> Iterator[str]: ...

    @abstractmethod
    def _generate(self, system: str, messages: list[ChatMessage]) -> str: ...

    def generate(self, system: str, messages: list[ChatMessage]) -> str:
        try:
            text = self._generate(system, messages)
        except LLMError:
            raise
        except Exception as exc:
            log.error("LLM request failed: %s", exc.__class__.__name__, exc_info=True)
            raise LLMError(exc.__class__.__name__) from exc
        if not text.strip():
            raise LLMError("Empty completion")
        return text

    def stream(self, system: str, messages: list[ChatMessage]) -> Iterator[str]:
        """Yield tokens as they arrive; yield one block when streaming is disabled."""
        if not self.streaming_enabled:
            yield self.generate(system, messages)
            return
        produced = False
        try:
            for token in self._stream(system, messages):
                if token:
                    produced = True
                    yield token
        except LLMError:
            raise
        except Exception as exc:
            log.error("LLM stream failed: %s", exc.__class__.__name__, exc_info=True)
            raise LLMError(exc.__class__.__name__) from exc
        if not produced:
            raise LLMError("Empty completion")
