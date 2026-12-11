from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALLOWED_ROLES = ("public", "engineering", "hr")
ALLOWED_DEPARTMENTS = ALLOWED_ROLES


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """A parsed markdown file plus the metadata that drives ACLs later."""

    doc_id: str
    source_path: str  # posix-style, relative to the corpus root
    title: str
    department: str
    acl_roles: tuple[str, ...]
    owner: str
    body: str
    content_hash: str
    tenant_id: str = "acme"

    @property
    def filename(self) -> str:
        return self.source_path.rsplit("/", 1)[-1]


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    heading_path: str
    text: str
    token_count: int
    content_hash: str


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source_path: str
    title: str
    chunk_index: int
    heading_path: str
    text: str
    token_count: int
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None
    exact_score: float | None = None
    channels: tuple[str, ...] = ()

    @property
    def filename(self) -> str:
        return self.source_path.rsplit("/", 1)[-1]


@dataclass(slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.cached_prompt_tokens += other.cached_prompt_tokens


@dataclass(slots=True)
class Generation:
    text: str
    model: str
    usage: Usage
    latency_ms: float
    finish_reason: str | None = None
    cost_usd: float = 0.0


@dataclass(slots=True)
class Answer:
    question: str
    text: str
    used_fallback: bool
    retrieved: list[RetrievedChunk]
    valid_citations: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    citation_status: str = "ok"  # ok | missing | unknown | fallback
    generation: Generation | None = None
    retrieval_ms: float = 0.0
    total_ms: float = 0.0
    trace_id: str = ""
    warnings: list[str] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)
    principal_subject: str = ""
    roles: tuple[str, ...] = ()
    tenant_id: str = ""


@dataclass(slots=True)
class IngestReport:
    documents_seen: int = 0
    documents_indexed: int = 0
    documents_skipped: int = 0
    documents_retired: int = 0
    chunks_written: int = 0
    chunks_deleted: int = 0
    total_tokens: int = 0
    duration_ms: float = 0.0
    indexed: list[dict[str, Any]] = field(default_factory=list)
