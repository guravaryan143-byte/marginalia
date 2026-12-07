from __future__ import annotations

from collections.abc import Iterator

from app.config import Settings
from app.core.errors import ConfigurationError
from app.llm.base import ChatMessage, LLMService


class OpenAILLM(LLMService):
    """OpenAI or any OpenAI-compatible chat endpoint (set LLM_BASE_URL for Ollama, vLLM, ...)."""

    def __init__(self, settings: Settings, client=None):
        super().__init__(settings.llm_streaming)
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        # OpenAI's own API wants max_completion_tokens; compatible servers expect max_tokens.
        self._token_param = "max_tokens" if settings.llm_base_url else "max_completion_tokens"
        if client is None:
            if settings.llm_api_key is None:
                raise ConfigurationError(
                    "LLM_API_KEY missing", user_message="AI service is not configured: set LLM_API_KEY."
                )
            from openai import OpenAI

            client = OpenAI(
                api_key=settings.llm_api_key.get_secret_value(),
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout_seconds,
                max_retries=2,
            )
        self._client = client

    def _request(self, system: str, messages: list[ChatMessage], stream: bool) -> dict:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
            self._token_param: self.max_tokens,
            "stream": stream,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        return kwargs

    def _generate(self, system: str, messages: list[ChatMessage]) -> str:
        response = self._client.chat.completions.create(**self._request(system, messages, False))
        return response.choices[0].message.content or ""

    def _stream(self, system: str, messages: list[ChatMessage]) -> Iterator[str]:
        for event in self._client.chat.completions.create(**self._request(system, messages, True)):
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content
