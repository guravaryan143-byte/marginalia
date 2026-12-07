from __future__ import annotations

from collections.abc import Iterator

from app.config import Settings
from app.core.errors import ConfigurationError
from app.llm.base import ChatMessage, LLMService


class AnthropicLLM(LLMService):
    """Claude via the Anthropic Messages API (LLM_TEMPERATURE does not apply to this provider)."""

    def __init__(self, settings: Settings, client=None):
        super().__init__(settings.llm_streaming)
        self.model = settings.llm_model
        self.max_tokens = settings.llm_max_tokens
        if client is None:
            if settings.llm_api_key is None:
                raise ConfigurationError(
                    "LLM_API_KEY missing", user_message="AI service is not configured: set LLM_API_KEY."
                )
            from anthropic import Anthropic

            client = Anthropic(
                api_key=settings.llm_api_key.get_secret_value(),
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout_seconds,
                max_retries=2,
            )
        self._client = client

    def _request(self, system: str, messages: list[ChatMessage]) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }

    def _generate(self, system: str, messages: list[ChatMessage]) -> str:
        response = self._client.messages.create(**self._request(system, messages))
        return "".join(block.text for block in response.content if block.type == "text")

    def _stream(self, system: str, messages: list[ChatMessage]) -> Iterator[str]:
        with self._client.messages.stream(**self._request(system, messages)) as stream:
            yield from stream.text_stream
