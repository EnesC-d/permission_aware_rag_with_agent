from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from permrag.api.app import create_app
from permrag.auth import mint_token
from permrag.config import Settings
from permrag.models import Answer, Generation, RetrievedChunk, Usage


def _settings(**overrides) -> Settings:
    values = {
        "jwt_secret": "api-test-secret-that-is-long-enough-123",
        "jwt_issuer": "permrag-test",
        "jwt_audience": "permrag-test",
        "llm_provider": "stub",
        "api_keys": {"demo-key": ["hr"]},
    }
    values.update(overrides)
    return Settings(**values)


def _answer(question: str) -> Answer:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="public:facts",
        source_path="public/facts.md",
        title="Facts",
        chunk_index=0,
        heading_path="Facts",
        text="The mascot is a puffin.",
        token_count=5,
        score=0.7,
        channels=("vector", "bm25"),
    )
    return Answer(
        question=question,
        text="The mascot is a puffin [facts.md].",
        used_fallback=False,
        retrieved=[chunk],
        valid_citations=["facts.md"],
        citation_status="ok",
        trace_id="trace-api-1",
        total_ms=12.5,
        generation=Generation(
            text="The mascot is a puffin [facts.md].",
            model="fake",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            latency_ms=8.0,
            cost_usd=0.0001,
        ),
        extras={"agent": {"tool_calls": 1, "llm_calls": 1, "steps": []}},
    )


@pytest.fixture()
def client(monkeypatch):
    settings = _settings()

    def fake_ask(question, *, principal, settings, k, agent=False, **kwargs):
        assert principal.roles
        return _answer(question)

    api_module = importlib.import_module("permrag.api.app")
    monkeypatch.setattr(api_module, "ask", fake_ask)
    return TestClient(create_app(settings)), settings


def test_health_is_public(client):
    http, _ = client
    response = http.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_requires_authentication(client):
    http, _ = client
    response = http.post("/chat", json={"message": "What is the mascot?"})
    assert response.status_code == 401


def test_chat_rejects_invalid_token(client):
    http, _ = client
    response = http.post(
        "/chat",
        headers={"Authorization": "Bearer not-a-token"},
        json={"message": "What is the mascot?"},
    )
    assert response.status_code == 401


def test_chat_returns_answer_and_trace(client):
    http, settings = client
    token = mint_token("alice", ["hr"], settings)
    response = http.post(
        "/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": "What is the mascot?", "k": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("The mascot")
    assert body["citations"] == ["facts.md"]
    assert body["trace_id"] == "trace-api-1"
    assert body["sources"][0]["channels"] == ["vector", "bm25"]
    assert response.headers["X-Trace-Id"] == "trace-api-1"


def test_roles_cannot_be_supplied_in_body(client):
    http, settings = client
    token = mint_token("alice", ["public"], settings)
    response = http.post(
        "/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": "What is the mascot?", "roles": ["hr"]},
    )
    assert response.status_code == 422


def test_api_key_authentication_and_whoami(client):
    http, _ = client
    response = http.get("/whoami", headers={"X-API-Key": "demo-key"})
    assert response.status_code == 200
    body = response.json()
    assert body["auth_method"] == "api_key"
    assert body["roles"] == ["public", "hr"]

    chat = http.post(
        "/chat",
        headers={"X-API-Key": "demo-key"},
        json={"message": "What is the mascot?"},
    )
    assert chat.status_code == 200
