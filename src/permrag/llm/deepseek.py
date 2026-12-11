from __future__ import annotations

import time
from typing import Any

import httpx

from permrag.config import Settings
from permrag.llm.base import LLMError, LLMHTTPError, MissingAPIKey, compute_cost
from permrag.models import Generation, Usage


class DeepSeekClient:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        key = settings.resolved_deepseek_key
        if not key:
            raise MissingAPIKey(
                "No DeepSeek API key found. Put DEEPSEEK_API_KEY=<your-key> in the "
                "project .env (or set PERMRAG_DEEPSEEK_API_KEY), or run with "
                "--provider stub for an offline demo."
            )
        self._key = key
        self._client = httpx.Client(
            base_url=settings.deepseek_base_url.rstrip("/"),
            timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=15.0),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "permrag/0.1",
            },
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "DeepSeekClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()



    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generation:
        payload: dict[str, Any] = {
            "model": self.settings.deepseek_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": (
                self.settings.llm_temperature if temperature is None else temperature
            ),
            "max_tokens": self.settings.llm_max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.TimeoutException as exc:
                last_error = LLMHTTPError(f"DeepSeek timed out: {exc}")
            except httpx.HTTPError as exc:
                last_error = LLMHTTPError(f"DeepSeek transport error: {exc}")
            else:
                if response.status_code < 400:
                    latency_ms = (time.perf_counter() - started) * 1000
                    return self._parse(response.json(), latency_ms)
                body = response.text[:500]
                if response.status_code in (429, 500, 502, 503, 504) and attempt < self.settings.llm_max_retries:
                    retry_after = response.headers.get("retry-after")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 1.5 * (attempt + 1)
                    time.sleep(delay)
                    last_error = LLMHTTPError(
                        f"DeepSeek HTTP {response.status_code}: {body}",
                        status_code=response.status_code,
                    )
                    continue
                if response.status_code == 401:
                    raise LLMHTTPError(
                        "DeepSeek rejected the API key (401). Check DEEPSEEK_API_KEY.",
                        status_code=401,
                    )
                raise LLMHTTPError(
                    f"DeepSeek HTTP {response.status_code}: {body}",
                    status_code=response.status_code,
                )
            if attempt < self.settings.llm_max_retries:
                time.sleep(1.5 * (attempt + 1))
        raise last_error or LLMHTTPError("DeepSeek request failed")

    def _parse(self, body: dict[str, Any], latency_ms: float) -> Generation:
        try:
            choice = body["choices"][0]
            text = (choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMHTTPError(f"Malformed DeepSeek response: {body!r}"[:500]) from exc

        raw_usage = body.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        cache_hit = int(
            raw_usage.get("prompt_cache_hit_tokens")
            or raw_usage.get("cached_tokens")
            or 0
        )
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=int(raw_usage.get("total_tokens") or prompt_tokens + completion_tokens),
            cached_prompt_tokens=cache_hit,
        )
        return Generation(
            text=text,
            model=str(body.get("model") or self.settings.deepseek_model),
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason"),
            cost_usd=compute_cost(self.settings, usage),
        )
