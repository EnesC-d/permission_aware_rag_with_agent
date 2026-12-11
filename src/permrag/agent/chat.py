from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from permrag.agent.tool import SEARCH_DOCS_TOOL
from permrag.config import Settings
from permrag.llm.base import LLMError, LLMHTTPError, MissingAPIKey
from permrag.llm.langchain_chat import message_text, message_usage
from permrag.llm.stub import StubLLM
from permrag.models import Usage


class AgentError(RuntimeError):
    pass


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class AgentTurn:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    model: str
    latency_ms: float
    cost_usd: float = 0.0


class AgentChat(Protocol):
    def invoke(self, messages: list[dict[str, Any]], *, use_tools: bool) -> AgentTurn: ...

    def close(self) -> None: ...


def _to_langchain(messages: list[dict[str, Any]]) -> list[Any]:
    converted: list[Any] = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "assistant":
            tool_calls = [
                {
                    "name": call["name"],
                    "args": call.get("arguments") or {},
                    "id": call["id"],
                    "type": "tool_call",
                }
                for call in message.get("tool_calls") or []
            ]
            converted.append(AIMessage(content=content, tool_calls=tool_calls))
        elif role == "tool":
            converted.append(
                ToolMessage(
                    content=content,
                    tool_call_id=str(message.get("tool_call_id", "")),
                )
            )
        else:
            raise AgentError(f"unknown message role: {role}")
    return converted


class LangChainAgentChat:
    def __init__(self, settings: Settings, *, model: Any | None = None) -> None:
        key = settings.resolved_deepseek_key
        if not key:
            raise MissingAPIKey(
                "No DeepSeek API key found. Put DEEPSEEK_API_KEY=<your-key> in the "
                "project .env, or use --provider stub for the offline agent."
            )
        self.settings = settings
        if model is None:
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                model=settings.deepseek_model,
                api_key=key,
                base_url=settings.deepseek_base_url,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )
        self._base_model = model
        self._tool_model = model.bind_tools([SEARCH_DOCS_TOOL], tool_choice="auto")

    def close(self) -> None:
        return None

    def invoke(self, messages: list[dict[str, Any]], *, use_tools: bool) -> AgentTurn:
        started = time.perf_counter()
        runnable = self._tool_model if use_tools else self._base_model
        try:
            message = runnable.invoke(_to_langchain(messages))
        except Exception as exc:  # noqa: BLE001 - normalized into LLMError
            status = getattr(exc, "status_code", None)
            if status == 401 or "Authentication" in type(exc).__name__:
                raise LLMHTTPError(
                    "DeepSeek rejected the API key (401). Check DEEPSEEK_API_KEY.",
                    status_code=401,
                ) from exc
            raise LLMError(f"Agent model call failed: {exc}") from exc

        raw_calls = getattr(message, "tool_calls", None) or []
        tool_calls = [
            ToolCall(
                id=str(call.get("id") or f"call_{index}"),
                name=str(call.get("name", "")),
                arguments=dict(call.get("args") or {}),
            )
            for index, call in enumerate(raw_calls, start=1)
        ]
        usage = message_usage(message)
        response_metadata = getattr(message, "response_metadata", {}) or {}
        return AgentTurn(
            text=message_text(message),
            tool_calls=tool_calls,
            usage=usage,
            model=str(response_metadata.get("model_name") or self.settings.deepseek_model),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class StubAgentChat:
    """Deterministic planner: split the question, search, then extract."""

    def __init__(self, fallback: str) -> None:
        self.fallback = fallback

    def close(self) -> None:
        return None

    def _question(self, messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message["role"] == "user":
                return str(message.get("content", ""))
        return ""

    @staticmethod
    def _subqueries(question: str) -> list[str]:
        parts = re.split(r"\s+and\s+|;\s*", question)
        cleaned = [part.strip(" ?.") for part in parts if len(part.strip()) > 8]
        if len(cleaned) <= 1:
            return [question]
        return cleaned[:3]

    @staticmethod
    def _tool_evidence(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for message in messages:
            if message["role"] != "tool":
                continue
            try:
                payload = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            for item in payload.get("results") or []:
                results.append(item)
        return results

    def _synthesize(self, question: str, messages: list[dict[str, Any]]) -> AgentTurn:
        started = time.perf_counter()
        evidence = self._tool_evidence(messages)
        if not evidence:
            text = self.fallback
            usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        else:
            blocks = []
            for index, item in enumerate(evidence, start=1):
                blocks.append(
                    f"[{index}] file={item.get('file', '')} | "
                    f"section={item.get('section', '')} | "
                    f"chunk_id={item.get('chunk_id', '')}\n{item.get('text', '')}"
                )
            prompt = f"QUESTION:\n{question}\n\nCONTEXT:\n" + "\n\n".join(blocks)
            generation = StubLLM(self.fallback).complete(system="", user=prompt)
            text = generation.text
            usage = generation.usage
        return AgentTurn(
            text=text,
            tool_calls=[],
            usage=usage,
            model="stub-agent",
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def invoke(self, messages: list[dict[str, Any]], *, use_tools: bool) -> AgentTurn:
        question = self._question(messages)
        has_tool_messages = any(message["role"] == "tool" for message in messages)
        if use_tools and not has_tool_messages:
            started = time.perf_counter()
            calls = [
                ToolCall(
                    id=f"stub-call-{index}",
                    name="search_docs",
                    arguments={"query": query, "doc_type": "any"},
                )
                for index, query in enumerate(self._subqueries(question), start=1)
            ]
            return AgentTurn(
                text="",
                tool_calls=calls,
                usage=Usage(prompt_tokens=max(len(question) // 4, 1)),
                model="stub-agent",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        if not use_tools and not has_tool_messages:
            # Forced synthesis: the caller already built a grounded prompt.
            started = time.perf_counter()
            system = next(
                (message["content"] for message in messages if message["role"] == "system"),
                "",
            )
            generation = StubLLM(self.fallback).complete(system=system, user=question)
            return AgentTurn(
                text=generation.text,
                tool_calls=[],
                usage=generation.usage,
                model="stub-agent",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        return self._synthesize(question, messages)


def build_agent_chat(settings: Settings, provider: str | None = None) -> AgentChat:
    provider = (provider or settings.llm_provider).lower()
    if provider == "stub":
        return StubAgentChat(settings.fallback_answer)
    if provider == "langchain":
        return LangChainAgentChat(settings)
    if provider == "deepseek":
        raise AgentError(
            "Agent mode needs a tool-calling provider. Use --provider langchain "
            "or --provider stub, or --no-agent for the direct client."
        )
    raise AgentError(f"Unknown agent provider: {provider}")
