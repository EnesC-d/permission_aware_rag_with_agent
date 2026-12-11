from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from permrag.models import Chunk, RetrievedChunk, SourceDocument

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class StoreError(RuntimeError):
    pass


class EmbeddingMismatchError(StoreError):
    pass


_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z][A-Z0-9]*(?:[_-][A-Z0-9]+)+|[A-Z]{2,}[0-9]*|\d{5,})\b"
)


def _identifiers(text: str) -> list[str]:
    """Error codes, ticket IDs, acronyms and long numeric identifiers."""
    return list(dict.fromkeys(_IDENTIFIER_RE.findall(text)))


class PgVectorStore:
    def __init__(self, dsn: str, dim: int, embedding_model: str) -> None:
        self.dsn = dsn
        self.dim = dim
        self.embedding_model = embedding_model
        self.conn: psycopg.Connection | None = None

    # -- lifecycle -------------------------------------------------------
    def connect(self) -> "PgVectorStore":
        if self.conn is None or self.conn.closed:
            self.conn = psycopg.connect(self.dsn, row_factory=dict_row)
            # register_vector() needs the type to exist, which may not be true
            # on the very first connection to a fresh database.
            self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self.conn.commit()
            register_vector(self.conn)
        return self

    def close(self) -> None:
        if self.conn is not None and not self.conn.closed:
            self.conn.close()
        self.conn = None

    def __enter__(self) -> "PgVectorStore":
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def db(self) -> psycopg.Connection:
        if self.conn is None or self.conn.closed:
            self.connect()
        assert self.conn is not None
        return self.conn

    # -- schema ----------------------------------------------------------
    def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8").format(dim=self.dim)
        statements = [s.strip() for s in sql.split(";") if s.strip()]
        with self.db.transaction():
            for statement in statements:
                self.db.execute(statement)

    def reset(self) -> None:
        with self.db.transaction():
            self.db.execute("TRUNCATE TABLE chunks, documents")

    def get_meta(self, key: str) -> str | None:
        row = self.db.execute(
            "SELECT value FROM index_meta WHERE key = %s", (key,)
        ).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute(
            """
            INSERT INTO index_meta (key, value, updated_at)
            VALUES (%s, %s, now())
            ON CONFLICT (key) DO UPDATE
                SET value = EXCLUDED.value, updated_at = now()
            """,
            (key, value),
        )
        self.db.commit()

    def check_embedding_compat(self) -> None:
        """Refuse to mix vectors from different models/dimensions."""
        chunks = self.db.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
        stored_model = self.get_meta("embedding_model")
        stored_dim = self.get_meta("embedding_dim")
        if chunks and (
            stored_model != self.embedding_model or str(self.dim) != stored_dim
        ):
            raise EmbeddingMismatchError(
                "Index was built with "
                f"{stored_model!r} ({stored_dim}d) but the current config is "
                f"{self.embedding_model!r} ({self.dim}d). Re-run with --rebuild "
                "or switch PERMRAG_EMBEDDING_PROVIDER/MODEL back."
            )
        if stored_model != self.embedding_model:
            self.set_meta("embedding_model", self.embedding_model)
        if str(self.dim) != stored_dim:
            self.set_meta("embedding_dim", str(self.dim))

    # -- writes ----------------------------------------------------------
    def get_document(self, source_path: str) -> dict[str, Any] | None:
        return self.db.execute(
            """
            SELECT doc_id, source_path, title, department, owner, acl_roles,
                   tenant_id, doc_version, content_hash, updated_at
            FROM documents
            WHERE source_path = %s AND deleted_at IS NULL
            """,
            (source_path,),
        ).fetchone()

    def replace_document(
        self,
        doc: SourceDocument,
        chunks: Sequence[Chunk],
        vectors: Sequence[np.ndarray],
    ) -> tuple[int, int, int]:
        """Atomically upsert a document and replace its chunks.

        Returns ``(doc_version, chunks_deleted, chunks_inserted)``.
        """
        if len(chunks) != len(vectors):
            raise StoreError("chunk/vector count mismatch")
        acl_roles = list(doc.acl_roles)
        with self.db.transaction():
            row = self.db.execute(
                """
                INSERT INTO documents
                    (doc_id, source_path, title, department, owner, acl_roles,
                     tenant_id, content_hash, doc_version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1)
                ON CONFLICT (doc_id) DO UPDATE SET
                    source_path  = EXCLUDED.source_path,
                    title        = EXCLUDED.title,
                    department   = EXCLUDED.department,
                    owner        = EXCLUDED.owner,
                    acl_roles    = EXCLUDED.acl_roles,
                    tenant_id    = EXCLUDED.tenant_id,
                    content_hash = EXCLUDED.content_hash,
                    doc_version  = documents.doc_version + 1,
                    updated_at   = now(),
                    deleted_at   = NULL
                RETURNING doc_version
                """,
                (
                    doc.doc_id,
                    doc.source_path,
                    doc.title,
                    doc.department,
                    doc.owner,
                    acl_roles,
                    doc.tenant_id,
                    doc.content_hash,
                ),
            ).fetchone()
            deleted = self.db.execute(
                "DELETE FROM chunks WHERE doc_id = %s", (doc.doc_id,)
            ).rowcount
            rows = [
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.chunk_index,
                    chunk.heading_path,
                    chunk.text,
                    chunk.token_count,
                    np.asarray(vector, dtype=np.float32),
                    acl_roles,
                    chunk.content_hash,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            with self.db.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks
                        (chunk_id, doc_id, chunk_index, heading_path, text,
                         token_count, embedding, acl_roles, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rows,
                )
        return int(row["doc_version"]), deleted, len(rows)

    def retire_missing(self, active_source_paths: Iterable[str]) -> list[str]:
        active = list(active_source_paths)
        with self.db.transaction():
            retired = self.db.execute(
                """
                UPDATE documents
                SET deleted_at = now()
                WHERE deleted_at IS NULL
                  AND NOT (source_path = ANY(%s::text[]))
                RETURNING doc_id
                """,
                (active,),
            ).fetchall()
            ids = [r["doc_id"] for r in retired]
            if ids:
                self.db.execute(
                    "DELETE FROM chunks WHERE doc_id = ANY(%s::text[])", (ids,)
                )
        return ids

    # -- reads -----------------------------------------------------------
    def search(
        self,
        query_vector: Sequence[float],
        k: int = 5,
        *,
        roles: Sequence[str],
        tenant_id: str,
        department: str | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Cosine similarity search with mandatory ACL and tenant pre-filters.

        The predicates run inside SQL, before ordering and LIMIT, so an
        unauthorised row is never a candidate and never reaches this process:

            documents.tenant_id = $tenant
            chunks.acl_roles && $roles

        Empty ``roles`` is legal and returns nothing (deny by default).
        ``None`` is rejected so no code path can accidentally read everything.
        """
        if roles is None:
            raise StoreError("roles are required; unrestricted search is not allowed")
        if not tenant_id:
            raise StoreError("tenant_id is required")
        vector = np.asarray(query_vector, dtype=np.float32)
        where = [
            "d.deleted_at IS NULL",
            "d.tenant_id = %s",
            "c.acl_roles && %s::text[]",
        ]
        params: list[Any] = [vector, tenant_id, list(roles)]
        if department:
            where.append("d.department = %s")
            params.append(department)
        params.extend([vector, k])
        rows = self.db.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, d.source_path, d.title, c.chunk_index,
                   c.heading_path, c.text, c.token_count,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {' AND '.join(where)}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            params,
        ).fetchall()
        results = [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                source_path=r["source_path"],
                title=r["title"],
                chunk_index=r["chunk_index"],
                heading_path=r["heading_path"],
                text=r["text"],
                token_count=r["token_count"],
                score=float(r["score"]),
                vector_score=float(r["score"]),
                channels=("vector",),
            )
            for r in rows
        ]
        if min_score is not None:
            results = [r for r in results if r.score >= min_score]
        return results

    def search_bm25(
        self,
        query_text: str,
        k: int = 20,
        *,
        roles: Sequence[str],
        tenant_id: str,
        department: str | None = None,
    ) -> list[RetrievedChunk]:
        """Postgres full-text keyword channel with the same ACL/tenant filter.

        ``plainto_tsquery`` (not ``websearch_``) avoids treating hyphens in
        error codes as negation operators.
        """
        if roles is None or not tenant_id:
            raise StoreError("roles and tenant_id are required")
        query_text = query_text.strip()
        if not query_text:
            return []
        where = [
            "d.deleted_at IS NULL",
            "d.tenant_id = %s",
            "c.acl_roles && %s::text[]",
            "c.tsv @@ plainto_tsquery('simple', %s)",
        ]
        params: list[Any] = [query_text, tenant_id, list(roles)]
        if department:
            where.append("d.department = %s")
            params.append(department)
        params.extend([query_text, k])
        rows = self.db.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, d.source_path, d.title, c.chunk_index,
                   c.heading_path, c.text, c.token_count,
                   ts_rank_cd(c.tsv, plainto_tsquery('simple', %s)) AS score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {' AND '.join(where)}
            ORDER BY score DESC, c.chunk_index ASC
            LIMIT %s
            """,
            params,
        ).fetchall()
        return [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                source_path=r["source_path"],
                title=r["title"],
                chunk_index=r["chunk_index"],
                heading_path=r["heading_path"],
                text=r["text"],
                token_count=r["token_count"],
                score=float(r["score"]),
                keyword_score=float(r["score"]),
                channels=("bm25",),
            )
            for r in rows
        ]

    def search_exact(
        self,
        query_text: str,
        k: int = 10,
        *,
        roles: Sequence[str],
        tenant_id: str,
        department: str | None = None,
    ) -> list[RetrievedChunk]:
        """Exact identifier channel for error codes and IDs.

        The vector and BM25 channels can both miss a rare token; an explicit
        ``ILIKE`` pass makes ``E_DB_TIMEOUT`` or ``HR-CANARY-…`` retrievable.
        """
        if roles is None or not tenant_id:
            raise StoreError("roles and tenant_id are required")
        identifiers = _identifiers(query_text)
        if not identifiers:
            return []
        patterns = [f"%{token}%" for token in identifiers[:5]]
        where = [
            "d.deleted_at IS NULL",
            "d.tenant_id = %s",
            "c.acl_roles && %s::text[]",
            "c.text ILIKE ANY(%s::text[])",
        ]
        params: list[Any] = [tenant_id, list(roles), patterns]
        if department:
            where.append("d.department = %s")
            params.append(department)
        params.append(k)
        rows = self.db.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, d.source_path, d.title, c.chunk_index,
                   c.heading_path, c.text, c.token_count, 1.0 AS score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE {' AND '.join(where)}
            ORDER BY c.chunk_index ASC
            LIMIT %s
            """,
            params,
        ).fetchall()
        return [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                source_path=r["source_path"],
                title=r["title"],
                chunk_index=r["chunk_index"],
                heading_path=r["heading_path"],
                text=r["text"],
                token_count=r["token_count"],
                score=1.0,
                exact_score=1.0,
                channels=("exact",),
            )
            for r in rows
        ]

    @staticmethod
    def _fuse(
        channels: Sequence[tuple[str, Sequence[RetrievedChunk]]],
        k: int,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Reciprocal rank fusion; RRF avoids comparing cosine with ts_rank."""
        slots: dict[str, dict[str, Any]] = {}
        for channel, hits in channels:
            for rank, hit in enumerate(hits, start=1):
                slot = slots.setdefault(
                    hit.chunk_id,
                    {"chunk": hit, "score": 0.0, "channels": []},
                )
                slot["score"] += 1.0 / (rrf_k + rank)
                slot["channels"].append(channel)
                if channel == "vector":
                    slot["vector_score"] = hit.vector_score
                elif channel == "bm25":
                    slot["keyword_score"] = hit.keyword_score
                elif channel == "exact":
                    slot["exact_score"] = hit.exact_score

        fused: list[RetrievedChunk] = []
        for slot in slots.values():
            fused.append(
                replace(
                    slot["chunk"],
                    score=round(float(slot["score"]), 6),
                    vector_score=slot.get("vector_score"),
                    keyword_score=slot.get("keyword_score"),
                    exact_score=slot.get("exact_score"),
                    channels=tuple(dict.fromkeys(slot["channels"])),
                )
            )
        fused.sort(key=lambda chunk: (-chunk.score, chunk.chunk_index, chunk.chunk_id))
        return fused[:k]

    def search_hybrid(
        self,
        query_text: str,
        query_vector: Sequence[float],
        k: int = 5,
        *,
        roles: Sequence[str],
        tenant_id: str,
        department: str | None = None,
        candidate_k: int = 20,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Vector + BM25 + exact-identifier retrieval fused with RRF.

        The ACL and tenant predicates are applied independently inside every
        channel, before that channel ranks or limits its candidates.
        """
        depth = max(candidate_k, k)
        vector_hits = self.search(
            query_vector,
            k=depth,
            roles=roles,
            tenant_id=tenant_id,
            department=department,
            min_score=min_score,
        )
        keyword_hits = self.search_bm25(
            query_text,
            k=depth,
            roles=roles,
            tenant_id=tenant_id,
            department=department,
        )
        exact_hits = self.search_exact(
            query_text,
            k=min(10, depth),
            roles=roles,
            tenant_id=tenant_id,
            department=department,
        )
        return self._fuse(
            [("vector", vector_hits), ("bm25", keyword_hits), ("exact", exact_hits)],
            k=k,
        )

    def list_documents(self) -> list[dict[str, Any]]:
        return self.db.execute(
            """
            SELECT d.doc_id, d.source_path, d.title, d.department, d.acl_roles,
                   d.tenant_id, d.doc_version, count(c.chunk_id) AS chunks,
                   coalesce(sum(c.token_count), 0) AS tokens
            FROM documents d
            LEFT JOIN chunks c ON c.doc_id = d.doc_id
            WHERE d.deleted_at IS NULL
            GROUP BY d.doc_id
            ORDER BY d.tenant_id, d.department, d.source_path
            """
        ).fetchall()

    def stats(self) -> dict[str, Any]:
        totals = self.db.execute(
            """
            SELECT
                (SELECT count(*) FROM documents WHERE deleted_at IS NULL) AS documents,
                (SELECT count(*) FROM chunks) AS chunks,
                (SELECT coalesce(sum(token_count), 0) FROM chunks) AS tokens,
                (SELECT count(*) FROM chunks WHERE cardinality(acl_roles) > 1)
                    AS multi_role_chunks
            """
        ).fetchone()
        by_dept = self.db.execute(
            """
            SELECT d.department,
                   count(DISTINCT d.doc_id) AS documents,
                   count(c.chunk_id) AS chunks
            FROM documents d
            LEFT JOIN chunks c ON c.doc_id = d.doc_id
            WHERE d.deleted_at IS NULL
            GROUP BY d.department
            ORDER BY d.department
            """
        ).fetchall()
        return {
            **totals,
            "by_department": [dict(r) for r in by_dept],
            "embedding_model": self.get_meta("embedding_model"),
            "embedding_dim": self.get_meta("embedding_dim"),
            "last_ingest_at": self.get_meta("last_ingest_at"),
        }

    def health(self) -> bool:
        try:
            return self.db.execute("SELECT 1").fetchone() is not None
        except psycopg.Error:
            return False

    def explain_filter(self, roles: Sequence[str], tenant_id: str) -> str:
        """Human-readable description of the enforced predicate (for traces/UI)."""
        return (
            f"documents.tenant_id = {json.dumps(tenant_id)} AND "
            f"chunks.acl_roles && {json.dumps(list(roles))}::text[]"
        )
