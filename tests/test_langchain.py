from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel
import pytest

from permrag.config import Settings
from permrag.llm import MissingAPIKey, build_llm
from permrag.llm.langchain_chat import LangChainDeepSeekChat


def _settings(**overrides) -> Settings:
    values = {
        "deepseek_api_key": "sk-test",
        "deepseek_base_url": "https://api.example.test",
        "deepseek_model": "deepseek-chat",
        "llm_temperature": 0.0,
    }
    values.update(overrides)
    return Settings(**values)


def test_langchain_adapter_uses_injected_model():
    model = FakeListChatModel(responses=["Answer [facts.md]"])
    chat = LangChainDeepSeekChat(_settings(), model=model)
    generation = chat.complete(system="system", user="question")
    assert generation.text == "Answer [facts.md]"
    assert generation.model == "deepseek-chat"
    assert generation.cost_usd == 0.0


def test_build_llm_returns_langchain_provider():
    chat = build_llm(_settings(), "langchain")
    assert isinstance(chat, LangChainDeepSeekChat)
    chat.close()


def test_langchain_provider_requires_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(MissingAPIKey):
        build_llm(_settings(deepseek_api_key=None), "langchain")


def test_stub_provider_still_offline():
    chat = build_llm(_settings(deepseek_api_key=None), "stub")
    generation = chat.complete(system="s", user="QUESTION:\nhello\n\nCONTEXT:\n")
    assert generation.model == "stub-deterministic"
