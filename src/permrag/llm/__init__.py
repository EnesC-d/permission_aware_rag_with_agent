from __future__ import annotations

from permrag.config import Settings
from permrag.llm.base import ChatClient, LLMError, LLMHTTPError, MissingAPIKey
from permrag.llm.deepseek import DeepSeekClient
from permrag.llm.stub import StubLLM

__all__ = [
    "build_llm",
    "ChatClient",
    "DeepSeekClient",
    "StubLLM",
    "LLMError",
    "LLMHTTPError",
    "MissingAPIKey",
]


def build_llm(settings: Settings, provider: str | None = None) -> ChatClient:
    provider = (provider or settings.llm_provider).lower()
    if provider == "stub":
        return StubLLM(settings.fallback_answer)
    if provider == "deepseek":
        return DeepSeekClient(settings)
    if provider == "langchain":
        # Lazy import keeps the offline stub path free of the SDK import cost.
        from permrag.llm.langchain_chat import LangChainDeepSeekChat

        return LangChainDeepSeekChat(settings)
    raise LLMError(f"Unknown LLM provider: {provider}")
