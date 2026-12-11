from __future__ import annotations

from typing import Protocol

from permrag.config import Settings
from permrag.models import Generation, Usage


class LLMError(RuntimeError):
    """Base class for generation failures."""


class MissingAPIKey(LLMError):
    pass


class LLMHTTPError(LLMError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ChatClient(Protocol):
    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generation: ...

    def close(self) -> None: ...


def compute_cost(settings: Settings, usage: Usage) -> float:
    cached = min(usage.cached_prompt_tokens, usage.prompt_tokens)
    fresh = max(usage.prompt_tokens - cached, 0)
    return (
        fresh / 1_000_000 * settings.price_input_per_mtok
        + cached / 1_000_000 * settings.price_cached_input_per_mtok
        + usage.completion_tokens / 1_000_000 * settings.price_output_per_mtok
    )
