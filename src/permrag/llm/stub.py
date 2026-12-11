from __future__ import annotations

import re
import time

from permrag.models import Generation, Usage

_TERM_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{2,}")
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "what", "which", "who", "how",
    "why", "when", "where", "does", "did", "can", "could", "should", "would",
    "with", "from", "that", "this", "these", "those", "have", "has", "had",
    "you", "your", "our", "their", "its", "about", "into", "over", "under",
    "there", "here", "then", "than", "but", "not", "any", "all", "may", "must",
    "will", "shall", "been", "being", "get", "got", "per", "use", "using",
}
_SOURCE_RE = re.compile(
    r"^\[(\d+)\] file=(?P<file>.+?) \| section=(?P<section>.*?) \| chunk_id=(?P<chunk>\S+)\n"
    r"(?P<text>.*?)(?=\n\[\d+\] file=|\Z)",
    re.MULTILINE | re.DOTALL,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class StubLLM:
    def __init__(self, fallback: str = "I couldn't find that in the documents you have access to.") -> None:
        self.fallback = fallback

    def close(self) -> None:
        return None

    def __enter__(self) -> "StubLLM":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def _sentences(self, text: str) -> list[str]:
        cleaned = re.sub(r"^#+\s.*$", "", text, flags=re.MULTILINE)
        return [s.strip() for s in _SENTENCE_RE.split(cleaned) if len(s.strip()) > 25]

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generation:
        started = time.perf_counter()
        question_match = re.search(r"QUESTION:\s*(.+?)\n\s*CONTEXT:", user, re.DOTALL)
        question = question_match.group(1).strip() if question_match else ""

        def _terms(value: str) -> set[str]:
            return {
                token.lower()
                for token in _TERM_RE.findall(value)
                if token.lower() not in _STOPWORDS
            }

        terms = _terms(question)

        ranked: list[tuple[int, str, str]] = []
        for match in _SOURCE_RE.finditer(user):
            filename = match.group("file")
            for sentence in self._sentences(match.group("text")):
                overlap = len(terms & _terms(sentence))
                if overlap:
                    ranked.append((overlap, sentence, filename))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if ranked:
            # Prefer sentences with at least two meaningful term matches; drop
            # weak single-word hits when stronger evidence exists.
            best = ranked[0][0]
            threshold = 2 if best >= 2 else 1
            ranked = [item for item in ranked if item[0] >= threshold]

        if not ranked:
            text = self.fallback
        else:
            picked: list[str] = []
            seen: set[str] = set()
            for _, sentence, filename in ranked:
                key = " ".join(sentence.lower().split())
                if key in seen:
                    continue
                seen.add(key)
                picked.append(f"{sentence} [{filename}]")
                if len(picked) >= 3:
                    break
            text = " ".join(picked)

        usage = Usage(
            prompt_tokens=max(len(user) // 4, 1),
            completion_tokens=max(len(text) // 4, 1),
            total_tokens=max((len(user) + len(text)) // 4, 1),
        )
        return Generation(
            text=text,
            model="stub-deterministic",
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason="stop",
            cost_usd=0.0,
        )
