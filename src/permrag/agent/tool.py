from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from permrag.auth import Principal
from permrag.config import Settings
from permrag.db.store import PgVectorStore
from permrag.ingest.embedder import Embedder
from permrag.models import ALLOWED_DEPARTMENTS, RetrievedChunk

SEARCH_DOCS_SCHEMA: dict[str, Any] = {
    "name": "search_docs",
    "description": (
        "Search Acme's internal document index. Use it for every factual claim. "
        "It returns the most relevant chunks the current user is allowed to see. "
        "Search separate parts of a multi-part question separately."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language search query. Include exact error codes, IDs or acronyms verbatim.",
            },
            "doc_type": {
                "type": "string",
                "enum": ["any", *ALLOWED_DEPARTMENTS],
                "description": "Optional department filter. It never overrides access control.",
                "default": "any",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

SEARCH_DOCS_TOOL = {"type": "function", "function": SEARCH_DOCS_SCHEMA}

# One 500-token chunk is roughly 2–3k characters. Truncating at 1.2k cut off
# the error-code section of some chunks and caused a false fallback.
MAX_TOOL_RESULT_CHARS = 4000


@dataclass(slots=True)
class ToolOutcome:
    payload: dict[str, Any]
    chunks: list[RetrievedChunk]
    latency_ms: float
    error: str | None = None


class SearchDocsTool:
    def __init__(
        self,
        store: PgVectorStore,
        embedder: Embedder,
        principal: Principal,
        settings: Settings,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.principal = principal
        self.settings = settings

    def run(self, arguments: dict[str, Any]) -> ToolOutcome:
        started = time.perf_counter()
        query = str(arguments.get("query") or "").strip()
        doc_type = str(arguments.get("doc_type") or "any").strip().lower()

        if not query:
            return self._error("query must be a non-empty string", started)
        if len(query) > 500:
            query = query[:500]
        if doc_type not in ("any", *ALLOWED_DEPARTMENTS):
            return self._error(
                f"invalid doc_type {doc_type!r}; expected any|"
                + "|".join(ALLOWED_DEPARTMENTS),
                started,
            )

        department = None if doc_type == "any" else doc_type
        try:
            vector = self.embedder.embed_query(query)
            if self.settings.retrieval_mode == "hybrid":
                chunks = self.store.search_hybrid(
                    query,
                    vector,
                    k=self.settings.top_k,
                    roles=self.principal.role_list,
                    tenant_id=self.principal.tenant_id,
                    department=department,
                    candidate_k=self.settings.candidate_k,
                    min_score=self.settings.min_score,
                )
            else:
                chunks = self.store.search(
                    vector,
                    k=self.settings.top_k,
                    roles=self.principal.role_list,
                    tenant_id=self.principal.tenant_id,
                    department=department,
                    min_score=self.settings.min_score,
                )
        except Exception as exc:  # noqa: BLE001 - becomes a tool error, not a crash
            return self._error(f"search failed: {exc}", started)

        payload = {
            "query": query,
            "doc_type": doc_type,
            "count": len(chunks),
            "results": [
                {
                    "chunk_id": chunk.chunk_id,
                    "file": chunk.filename,
                    "section": chunk.heading_path,
                    "score": round(chunk.score, 6),
                    "channels": list(chunk.channels),
                    "text": chunk.text[:MAX_TOOL_RESULT_CHARS],
                }
                for chunk in chunks
            ],
        }
        if not chunks:
            payload["note"] = (
                "No documents matched within this user's access. Do not invent an answer."
            )
        return ToolOutcome(
            payload=payload,
            chunks=chunks,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _error(self, message: str, started: float) -> ToolOutcome:
        return ToolOutcome(
            payload={"error": message, "count": 0, "results": []},
            chunks=[],
            latency_ms=(time.perf_counter() - started) * 1000,
            error=message,
        )
