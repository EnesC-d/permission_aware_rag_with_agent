from __future__ import annotations

import numpy as np
import pytest

from permrag.agent.chat import AgentTurn, StubAgentChat, ToolCall
from permrag.agent.runner import run_agent
from permrag.agent.tool import SEARCH_DOCS_SCHEMA, SearchDocsTool
from permrag.auth import Principal
from permrag.config import Settings
from permrag.ingest.embedder import HashingEmbedder
from permrag.models import Chunk, SourceDocument, Usage

pytestmark = pytest.mark.integration


def _seed(
    store,
    *,
    text="deployment rollback procedure",
    acl=("engineering",),
    doc_id="eng:runbook",
    path="engineering/runbook.md",
    department="engineering",
):
    doc = SourceDocument(
        doc_id=doc_id,
        source_path=path,
        title="Runbook",
        department=department,
        acl_roles=acl,
        owner="platform",
        body="body",
        content_hash=f"hash-{doc_id}",
    )
    chunk = Chunk(
        chunk_id=f"{doc_id}-0",
        doc_id=doc_id,
        chunk_index=0,
        heading_path="Runbook",
        text=text,
        token_count=4,
        content_hash="c0",
    )
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0
    store.replace_document(doc, [chunk], [vector])


def test_tool_schema_does_not_accept_roles_or_tenant():
    properties = SEARCH_DOCS_SCHEMA["parameters"]["properties"]
    assert set(properties) == {"query", "doc_type"}
    assert "roles" not in properties
    assert "tenant" not in properties


def test_tool_doc_type_cannot_widen_acl(store):
    _seed(store)
    principal = Principal.dev(["engineering"], subject="carol")
    tool = SearchDocsTool(
        store,
        HashingEmbedder(384),
        principal,
        Settings(
            llm_provider="stub",
            retrieval_mode="vector",
            min_score=0.0,
            top_k=5,
        ),
    )
    allowed = tool.run({"query": "deployment rollback", "doc_type": "engineering"})
    assert allowed.chunks
    denied = tool.run({"query": "deployment rollback", "doc_type": "hr"})
    assert denied.chunks == []
    assert denied.payload["count"] == 0


class _LoopingChat:
    """Always asks for another search; the runner must stop it at the cap."""

    def __init__(self) -> None:
        self.tool_turns = 0
        self.final_turns = 0

    def close(self) -> None:
        return None

    def invoke(self, messages, *, use_tools: bool) -> AgentTurn:
        if use_tools:
            self.tool_turns += 1
            return AgentTurn(
                text="",
                tool_calls=[
                    ToolCall(
                        id=f"call-{self.tool_turns}",
                        name="search_docs",
                        arguments={"query": "deployment rollback", "doc_type": "any"},
                    )
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
                model="fake-loop",
                latency_ms=1.0,
            )
        self.final_turns += 1
        return AgentTurn(
            text="Final answer [runbook.md]",
            tool_calls=[],
            usage=Usage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
            model="fake-loop",
            latency_ms=1.0,
        )


def test_agent_stops_at_tool_call_cap(store, test_settings):
    _seed(store)
    settings = test_settings()
    settings.agent_max_tool_calls = 4
    settings.retrieval_mode = "vector"
    settings.min_score = 0.0
    chat = _LoopingChat()

    result = run_agent(
        "Where is the deployment rollback documented?",
        principal=Principal.dev(["engineering"], subject="carol"),
        settings=settings,
        store=store,
        embedder=HashingEmbedder(384),
        chat=chat,
    )

    assert result.tool_calls == 4
    assert len(result.steps) == 4
    assert chat.tool_turns == 4  # never a fifth tool turn
    assert chat.final_turns == 1  # forced synthesis without tools
    assert result.text == "Final answer [runbook.md]"
    assert result.usage.prompt_tokens == 60  # four 10s + one 20
    assert result.usage.completion_tokens == 9  # four 1s + one 5


def test_stub_agent_decomposes_multi_part_question(store, test_settings):
    _seed(store, text="Parental leave is 16 weeks and can be split into three blocks.")
    _seed(
        store,
        doc_id="public:travel",
        text="The international meal per diem is 110 dollars per day.",
        acl=("public",),
        path="public/travel.md",
        department="public",
    )
    settings = test_settings()
    settings.retrieval_mode = "hybrid"
    settings.min_score = 0.0

    result = run_agent(
        "How long is parental leave and what is the meal per diem?",
        principal=Principal.dev(["hr"], subject="bob"),
        settings=settings,
        store=store,
        embedder=HashingEmbedder(384),
        chat=StubAgentChat(settings.fallback_answer),
    )

    assert len(result.steps) == 2
    assert result.tool_calls == 2
    assert result.text != settings.fallback_answer
    assert "runbook.md" in result.text or "travel.md" in result.text
