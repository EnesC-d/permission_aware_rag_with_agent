from __future__ import annotations

import json
import time
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import psycopg

from permrag.agent import run_agent
from permrag.auth import Principal
from permrag.config import Settings, get_settings
from permrag.db.store import PgVectorStore
from permrag.ingest.embedder import Embedder, build_embedder
from permrag.llm import build_llm
from permrag.models import Answer, Generation, RetrievedChunk
from permrag.rag.citations import check_citations, strip_unknown_citations
from permrag.rag.langchain_retriever import PermRAGRetriever, from_document
from permrag.rag.prompt import build_prompt


@contextmanager
def open_store(settings: Settings) -> Iterator[PgVectorStore]:
    if settings.db_mode == "embedded":
        from permrag.db.embedded import ensure_embedded

        ensure_embedded(settings)
    store = PgVectorStore(
        settings.database_url,
        dim=settings.embedding_dim,
        embedding_model=settings.embedding_model,
    )
    try:
        store.connect()
        store.init_schema()
        yield store
    except psycopg.OperationalError as exc:
        raise RuntimeError(
            f"Cannot connect to PostgreSQL at {settings.database_url}. "
            "Start it with `permrag db start` (embedded mode) or set "
            "PERMRAG_DB_MODE=external and PERMRAG_DATABASE_URL."
        ) from exc
    finally:
        store.close()


@lru_cache(maxsize=2)
def _cached_embedder(
    provider: str, model_dir: str, dim: int, batch_size: int
) -> Embedder:
    # build_embedder only reads these four settings fields.
    class _EmbedderSettings:
        embedding_provider = provider
        embedding_model_dir = Path(model_dir)
        embedding_dim = dim
        embedding_batch_size = batch_size

    return build_embedder(_EmbedderSettings)  # type: ignore[arg-type]


def get_embedder(settings: Settings) -> Embedder:
    return _cached_embedder(
        settings.embedding_provider,
        str(settings.embedding_model_dir),
        settings.embedding_dim,
        settings.embedding_batch_size,
    )


def _write_trace(settings: Settings, answer: Answer, k: int, provider: str) -> None:
    if not settings.trace_enabled:
        return
    try:
        settings.trace_dir.mkdir(parents=True, exist_ok=True)
        path = settings.trace_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        generation = answer.generation
        record = {
            "trace_id": answer.trace_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": answer.question,
            "provider": provider,
            "principal": answer.principal_subject,
            "roles": list(answer.roles),
            "tenant_id": answer.tenant_id,
            "auth_method": answer.extras.get("auth_method"),
            "fallback_reason": answer.extras.get("fallback_reason"),
            "model": generation.model if generation else None,
            "k": k,
            "retrieval_ms": round(answer.retrieval_ms, 2),
            "total_ms": round(answer.total_ms, 2),
            "used_fallback": answer.used_fallback,
            "citation_status": answer.citation_status,
            "valid_citations": answer.valid_citations,
            "unknown_citations": answer.unknown_citations,
            "retrieved": [
                {
                    "chunk_id": chunk.chunk_id,
                    "file": chunk.filename,
                    "score": round(chunk.score, 4),
                }
                for chunk in answer.retrieved
            ],
            "usage": {
                "prompt_tokens": generation.usage.prompt_tokens if generation else 0,
                "completion_tokens": generation.usage.completion_tokens if generation else 0,
            },
            "cost_usd": round(generation.cost_usd, 6) if generation else 0.0,
            "agent": answer.extras.get("agent"),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Tracing must never break an answer.
        pass


def ask(
    question: str,
    *,
    principal: Principal,
    settings: Settings | None = None,
    k: int | None = None,
    provider: str | None = None,
    agent: bool | None = None,
    store: PgVectorStore | None = None,
    embedder: Embedder | None = None,
    llm=None,
) -> Answer:
    settings = settings or get_settings()
    question = question.strip()
    if not question:
        raise ValueError("question cannot be empty")
    if principal is None:
        raise ValueError("an authenticated principal is required")
    k = k or settings.top_k
    provider = (provider or settings.llm_provider).lower()
    use_agent = settings.agent_enabled if agent is None else agent
    if llm is not None:
        # Explicit single-shot injection (tests, custom clients).
        use_agent = False
    agent_fallback_warning: str | None = None
    if use_agent and provider == "deepseek":
        use_agent = False
        agent_fallback_warning = (
            "agent mode is unavailable for the direct DeepSeek client; "
            "used single-shot retrieval instead"
        )

    answer = Answer(
        question=question,
        text="",
        used_fallback=False,
        retrieved=[],
        trace_id=uuid.uuid4().hex,
        principal_subject=principal.subject,
        roles=tuple(principal.role_list),
        tenant_id=principal.tenant_id,
    )
    started = time.perf_counter()

    with ExitStack() as stack:
        active_store = store if store is not None else stack.enter_context(
            open_store(settings)
        )
        embedder = embedder or get_embedder(settings)

        answer.extras["auth_method"] = principal.auth_method
        answer.extras["acl_filter"] = active_store.explain_filter(
            principal.role_list, principal.tenant_id
        )
        if agent_fallback_warning:
            answer.warnings.append(agent_fallback_warning)

        if use_agent:
            result = run_agent(
                question,
                principal=principal,
                settings=settings,
                store=active_store,
                embedder=embedder,
                provider=provider,
            )
            chunks = result.evidence
            text = result.text
            answer.retrieval_ms = result.retrieval_ms
            answer.retrieved = chunks
            answer.generation = Generation(
                text=result.text,
                model=result.model,
                usage=result.usage,
                latency_ms=result.latency_ms,
                cost_usd=result.cost_usd,
            )
            answer.extras["agent"] = result.trace()
            answer.extras["fallback_reason"] = result.fallback_reason
            if result.used_fallback:
                answer.text = text
                answer.used_fallback = True
                answer.citation_status = "fallback"
                answer.total_ms = (time.perf_counter() - started) * 1000
                _write_trace(settings, answer, k, provider)
                return answer
        else:
            client = llm
            if client is None:
                client = build_llm(settings, provider)
                stack.callback(client.close)

            t0 = time.perf_counter()
            # LangChain retriever; roles are bound here, never supplied by the
            # query or by the model.
            retriever = PermRAGRetriever(
                store=active_store,
                embedder=embedder,
                roles=tuple(principal.role_list),
                tenant_id=principal.tenant_id,
                k=k,
                min_score=settings.min_score,
                mode=settings.retrieval_mode,
                candidate_k=settings.candidate_k,
            )
            documents = retriever.invoke(question)
            chunks = [from_document(document) for document in documents]
            answer.retrieval_ms = (time.perf_counter() - t0) * 1000
            answer.retrieved = chunks

            if not chunks:
                answer.text = settings.fallback_answer
                answer.used_fallback = True
                answer.citation_status = "fallback"
                answer.extras["fallback_reason"] = "no_authorized_context"
                answer.warnings.append("no chunks passed ACL/tenant/score filters")
                answer.total_ms = (time.perf_counter() - started) * 1000
                _write_trace(settings, answer, k, provider)
                return answer

            system, user = build_prompt(question, chunks, settings.fallback_answer)
            generation = client.complete(system=system, user=user)
            text = generation.text.strip()
            answer.generation = generation

        if not text:
            text = settings.fallback_answer
            answer.warnings.append("empty model response replaced with fallback")

        valid, unknown = check_citations(text, chunks)
        allowed_files = [c.filename for c in chunks]
        if unknown:
            answer.warnings.append(
                "model cited files that were not retrieved: " + ", ".join(unknown)
            )
            text = strip_unknown_citations(text, allowed_files)

        if text.strip() == settings.fallback_answer.strip():
            answer.used_fallback = True
            answer.citation_status = "fallback"
            answer.extras.setdefault("fallback_reason", "model_insufficient_context")
        elif not valid:
            answer.citation_status = "missing"
            answer.warnings.append("answer has no citation to a retrieved file")
        elif unknown:
            answer.citation_status = "unknown"
        else:
            answer.citation_status = "ok"

        answer.text = text
        answer.valid_citations = valid
        answer.unknown_citations = unknown
        answer.total_ms = (time.perf_counter() - started) * 1000
        _write_trace(settings, answer, k, provider)
        return answer


def search_only(
    query: str,
    *,
    principal: Principal,
    settings: Settings | None = None,
    k: int = 5,
) -> list[RetrievedChunk]:
    settings = settings or get_settings()
    embedder = get_embedder(settings)
    with open_store(settings) as store:
        retriever = PermRAGRetriever(
            store=store,
            embedder=embedder,
            roles=tuple(principal.role_list),
            tenant_id=principal.tenant_id,
            k=k,
            min_score=settings.min_score,
            mode=settings.retrieval_mode,
            candidate_k=settings.candidate_k,
        )
        return [from_document(document) for document in retriever.invoke(query)]
