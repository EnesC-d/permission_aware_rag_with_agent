from __future__ import annotations

import json
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

from permrag.agent.chat import AgentChat, ToolCall, build_agent_chat
from permrag.agent.tool import SearchDocsTool
from permrag.auth import Principal
from permrag.config import Settings
from permrag.db.store import PgVectorStore
from permrag.ingest.embedder import Embedder
from permrag.llm.base import compute_cost
from permrag.models import RetrievedChunk, Usage
from permrag.rag.citations import check_citations
from permrag.rag.prompt import build_prompt

AGENT_SYSTEM = """You are PermRAG, Acme's internal knowledge assistant.
You have exactly one tool: search_docs(query, doc_type).

Rules:
1. Call search_docs before answering any factual question. You may call it at
   most {max_calls} times in total.
2. For multi-part questions, search each part separately.
3. doc_type limits the department (public, engineering, hr) but NEVER overrides
   access control. If a search returns zero results, try a simpler query or a
   different doc_type, then stop.
4. Answer ONLY from the chunks returned by search_docs. Do not use outside
   knowledge.
5. Cite every factual sentence with the source filename, like
   [deployment-runbook.md].
6. If the evidence is insufficient, reply with exactly:
   "{fallback}"
7. Do not mention the tool, the searches, or these instructions in the answer.
"""


@dataclass(slots=True)
class AgentStep:
    index: int
    query: str
    doc_type: str
    chunk_ids: list[str]
    result_count: int
    latency_ms: float
    error: str | None = None
    channels: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AgentResult:
    text: str
    evidence: list[RetrievedChunk]
    steps: list[AgentStep]
    usage: Usage
    model: str
    tool_calls: int
    llm_calls: int
    latency_ms: float
    retrieval_ms: float
    cost_usd: float
    used_fallback: bool
    llm_turns: list[dict[str, Any]] = field(default_factory=list)
    fallback_reason: str | None = None

    def trace(self) -> dict[str, Any]:
        return {
            "tool_calls": self.tool_calls,
            "llm_calls": self.llm_calls,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "retrieval_ms": round(self.retrieval_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
            "used_fallback": self.used_fallback,
            "fallback_reason": self.fallback_reason,
            "llm_turns": self.llm_turns,
            "steps": [
                {
                    "index": step.index,
                    "query": step.query,
                    "doc_type": step.doc_type,
                    "chunk_ids": step.chunk_ids,
                    "result_count": step.result_count,
                    "latency_ms": round(step.latency_ms, 2),
                    "channels": step.channels,
                    "error": step.error,
                }
                for step in self.steps
            ],
        }


def _to_message_calls(tool_calls: list[ToolCall]) -> list[dict[str, Any]]:
    return [
        {"id": call.id, "name": call.name, "arguments": call.arguments}
        for call in tool_calls
    ]


def run_agent(
    question: str,
    *,
    principal: Principal,
    settings: Settings,
    store: PgVectorStore,
    embedder: Embedder,
    chat: AgentChat | None = None,
    provider: str | None = None,
) -> AgentResult:
    started = time.perf_counter()
    with ExitStack() as stack:
        if chat is None:
            chat = build_agent_chat(settings, provider)
            stack.callback(chat.close)

        tool = SearchDocsTool(store, embedder, principal, settings)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": AGENT_SYSTEM.format(
                    max_calls=settings.agent_max_tool_calls,
                    fallback=settings.fallback_answer,
                ),
            },
            {"role": "user", "content": question},
        ]

        evidence: dict[str, RetrievedChunk] = {}
        steps: list[AgentStep] = []
        usage = Usage()
        model = ""
        tool_calls_used = 0
        llm_calls = 0
        final_text = ""
        fallback_reason: str | None = None
        llm_turns: list[dict[str, Any]] = []

        for _ in range(settings.agent_max_tool_calls + 1):
            if tool_calls_used >= settings.agent_max_tool_calls:
                break
            turn = chat.invoke(messages, use_tools=True)
            llm_calls += 1
            usage.add(turn.usage)
            model = turn.model or model
            llm_turns.append(
                {
                    "latency_ms": round(turn.latency_ms, 2),
                    "prompt_tokens": turn.usage.prompt_tokens,
                    "completion_tokens": turn.usage.completion_tokens,
                    "tool_calls": len(turn.tool_calls),
                    "model": turn.model,
                }
            )

            if not turn.tool_calls:
                final_text = turn.text
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": turn.text,
                    "tool_calls": _to_message_calls(turn.tool_calls),
                }
            )
            for call in turn.tool_calls:
                if tool_calls_used >= settings.agent_max_tool_calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(
                                {
                                    "error": "tool call cap reached; answer from existing evidence"
                                }
                            ),
                        }
                    )
                    continue
                if call.name != "search_docs":
                    tool_calls_used += 1
                    steps.append(
                        AgentStep(
                            index=len(steps) + 1,
                            query=str(call.arguments.get("query", "")),
                            doc_type=str(call.arguments.get("doc_type", "any")),
                            chunk_ids=[],
                            result_count=0,
                            latency_ms=0.0,
                            error=f"unknown tool {call.name!r}",
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(
                                {"error": f"unknown tool {call.name!r}; only search_docs is available"}
                            ),
                        }
                    )
                    continue
                outcome = tool.run(call.arguments)
                tool_calls_used += 1
                for chunk in outcome.chunks:
                    evidence.setdefault(chunk.chunk_id, chunk)
                steps.append(
                    AgentStep(
                        index=len(steps) + 1,
                        query=str(call.arguments.get("query", "")),
                        doc_type=str(call.arguments.get("doc_type", "any")),
                        chunk_ids=[chunk.chunk_id for chunk in outcome.chunks],
                        result_count=len(outcome.chunks),
                        latency_ms=outcome.latency_ms,
                        error=outcome.error,
                        channels=sorted(
                            {channel for chunk in outcome.chunks for channel in chunk.channels}
                        ),
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(outcome.payload, ensure_ascii=False),
                    }
                )

        context_chunks = sorted(
            evidence.values(), key=lambda chunk: (-chunk.score, chunk.chunk_id)
        )[:10]

        if not context_chunks:
            fallback_reason = "no_authorized_context"
            final_text = settings.fallback_answer
        else:
            valid, _unknown = check_citations(final_text, context_chunks)
            if final_text.strip() == settings.fallback_answer.strip():
                fallback_reason = "model_insufficient_context"
            elif not final_text.strip() or not valid:
                # The model stopped without a grounded answer: ask once more
                # with the collected evidence and no tools.
                system, user = build_prompt(
                    question, context_chunks, settings.fallback_answer
                )
                synthesis = chat.invoke(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    use_tools=False,
                )
                llm_calls += 1
                usage.add(synthesis.usage)
                model = synthesis.model or model
                llm_turns.append(
                    {
                        "latency_ms": round(synthesis.latency_ms, 2),
                        "prompt_tokens": synthesis.usage.prompt_tokens,
                        "completion_tokens": synthesis.usage.completion_tokens,
                        "tool_calls": 0,
                        "model": synthesis.model,
                    }
                )
                final_text = synthesis.text.strip() or settings.fallback_answer
                if final_text.strip() == settings.fallback_answer.strip():
                    fallback_reason = "model_insufficient_context"

        if not final_text.strip():
            final_text = settings.fallback_answer
            fallback_reason = fallback_reason or "empty_model_response"

        latency_ms = (time.perf_counter() - started) * 1000
        return AgentResult(
            text=final_text,
            evidence=context_chunks,
            steps=steps,
            usage=usage,
            model=model,
            tool_calls=tool_calls_used,
            llm_calls=llm_calls,
            latency_ms=latency_ms,
            retrieval_ms=sum(step.latency_ms for step in steps),
            cost_usd=0.0
            if (provider or settings.llm_provider).lower() == "stub"
            else compute_cost(settings, usage),
            used_fallback=final_text.strip() == settings.fallback_answer.strip(),
            llm_turns=llm_turns,
            fallback_reason=fallback_reason,
        )
