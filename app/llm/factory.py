from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMService


def create_llm(settings: Settings) -> LLMService:
    if settings.llm_provider == "openai":
        from app.llm.openai_provider import OpenAILLM

        return OpenAILLM(settings)
    from app.llm.anthropic_provider import AnthropicLLM

    return AnthropicLLM(settings)
