from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

from permrag.config import Settings
from permrag.llm.base import LLMError, LLMHTTPError, MissingAPIKey, compute_cost
from permrag.models import Generation, Usage


def message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content).strip()


def message_usage(message: AIMessage) -> Usage:
    metadata = getattr(message, "usage_metadata", None) or {}
    prompt_tokens = int(metadata.get("input_tokens") or 0)
    completion_tokens = int(metadata.get("output_tokens") or 0)
    total_tokens = int(metadata.get("total_tokens") or prompt_tokens + completion_tokens)
    details = metadata.get("input_token_details") or {}
    cached = int(details.get("cache_read") or 0)
    if not prompt_tokens:
        # Older OpenAI-compatible responses expose token_usage instead.
        raw: dict[str, Any] = (message.response_metadata or {}).get("token_usage") or {}
        prompt_tokens = int(raw.get("prompt_tokens") or 0)
        completion_tokens = int(raw.get("completion_tokens") or 0)
        total_tokens = int(raw.get("total_tokens") or prompt_tokens + completion_tokens)
        cached = int(raw.get("prompt_cache_hit_tokens") or 0)
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_prompt_tokens=cached,
    )


class LangChainDeepSeekChat:
    def __init__(self, settings: Settings, *, model: Any | None = None) -> None:
        key = settings.resolved_deepseek_key
        if not key:
            raise MissingAPIKey(
                "No DeepSeek API key found. Put DEEPSEEK_API_KEY=<your-key> in the "
                "project .env (or set PERMRAG_DEEPSEEK_API_KEY), or run with "
                "--provider stub for an offline demo."
            )
        self.settings = settings
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system}"),
                ("human", "{user}"),
            ]
        )
        if model is None:
            # Imported lazily so `--provider stub` does not need the SDK.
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
        self._model = model

    def close(self) -> None:
        return None

    def __enter__(self) -> "LangChainDeepSeekChat":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generation:
        started = time.perf_counter()
        try:
            message = (self._prompt | self._model).invoke(
                {"system": system, "user": user}
            )
        except Exception as exc:  # noqa: BLE001 - normalized into LLMError
            status = getattr(exc, "status_code", None)
            if status == 401 or "Authentication" in type(exc).__name__:
                raise LLMHTTPError(
                    "DeepSeek rejected the API key (401). Check DEEPSEEK_API_KEY.",
                    status_code=401,
                ) from exc
            raise LLMError(f"LangChain/DeepSeek call failed: {exc}") from exc

        usage = message_usage(message)
        latency_ms = (time.perf_counter() - started) * 1000
        response_metadata = getattr(message, "response_metadata", {}) or {}
        return Generation(
            text=message_text(message),
            model=str(response_metadata.get("model_name") or self.settings.deepseek_model),
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=response_metadata.get("finish_reason"),
            cost_usd=compute_cost(self.settings, usage),
        )
