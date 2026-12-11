from __future__ import annotations

import json

import httpx
import pytest

from permrag.config import Settings
from permrag.llm.deepseek import DeepSeekClient, LLMHTTPError, MissingAPIKey


def _settings(**overrides) -> Settings:
    values = {
        "deepseek_api_key": "sk-test",
        "deepseek_base_url": "https://api.example.test",
        "deepseek_model": "deepseek-chat",
        "llm_temperature": 0.0,
        "price_input_per_mtok": 1.0,
        "price_cached_input_per_mtok": 0.1,
        "price_output_per_mtok": 2.0,
        "llm_max_retries": 0,
    }
    values.update(overrides)
    return Settings(**values)


def test_complete_sends_expected_request_and_parses_usage():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Answer [a.md]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_cache_hit_tokens": 40,
                },
            },
        )

    client = DeepSeekClient(_settings(), transport=httpx.MockTransport(handler))
    generation = client.complete(system="system", user="user")

    assert captured["auth"] == "Bearer sk-test"
    payload = captured["payload"]
    assert payload["model"] == "deepseek-chat"
    assert payload["temperature"] == 0.0
    assert payload["messages"][0]["role"] == "system"
    assert generation.text == "Answer [a.md]"
    assert generation.usage.prompt_tokens == 100
    assert generation.usage.completion_tokens == 20
    assert generation.usage.cached_prompt_tokens == 40
    # 60 fresh input @ $1/M + 40 cached @ $0.1/M + 20 output @ $2/M
    assert generation.cost_usd == pytest.approx(0.000104)


def test_missing_key_raises_actionable_error(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(MissingAPIKey) as exc:
        DeepSeekClient(_settings(deepseek_api_key=None))
    assert "DEEPSEEK_API_KEY" in str(exc.value)


def test_401_is_surfaced_without_retry():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    client = DeepSeekClient(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMHTTPError) as exc:
        client.complete(system="s", user="u")
    assert exc.value.status_code == 401
    assert "API key" in str(exc.value)
