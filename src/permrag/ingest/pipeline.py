from __future__ import annotations

import time
from datetime import datetime, timezone

from permrag.config import Settings
from permrag.db.store import PgVectorStore, StoreError
from permrag.ingest.chunker import CHUNKER_VERSION, chunk_markdown
from permrag.ingest.embedder import build_embedder
from permrag.ingest.loader import load_corpus
from permrag.models import IngestReport


def run_ingest(
    settings: Settings,
    *,
    rebuild: bool = False,
    force: bool = False,
    progress=None,
) -> IngestReport:
    report = IngestReport()
    started = time.perf_counter()

    documents = load_corpus(settings.data_dir)
    report.documents_seen = len(documents)

    if settings.db_mode == "embedded":
        from permrag.db.embedded import ensure_embedded

        ensure_embedded(settings)

    embedder = build_embedder(settings)
    with PgVectorStore(
        settings.database_url,
        dim=settings.embedding_dim,
        embedding_model=embedder.name,
    ) as store:
        store.init_schema()
        if rebuild:
            store.reset()
        store.check_embedding_compat()
        stored_chunker = store.get_meta("chunker_version")
        if not rebuild and stored_chunker and stored_chunker != str(CHUNKER_VERSION):
            raise StoreError(
                f"Chunker changed (index v{stored_chunker}, code v{CHUNKER_VERSION}). "
                "Re-run with --rebuild to re-chunk the corpus."
            )

        for doc in documents:
            existing = store.get_document(doc.source_path)
            if (
                existing
                and existing["content_hash"] == doc.content_hash
                and not force
                and not rebuild
            ):
                report.documents_skipped += 1
                if progress:
                    progress(f"skip   {doc.source_path} (unchanged)")
                continue

            chunks = chunk_markdown(
                doc.body,
                doc_id=doc.doc_id,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                encoding_name=settings.tiktoken_encoding,
            )
            if not chunks:
                if progress:
                    progress(f"warn   {doc.source_path} produced no chunks")
                continue
            embed_started = time.perf_counter()
            vectors = embedder.embed_documents([c.text for c in chunks])
            embedding_ms = (time.perf_counter() - embed_started) * 1000
            version, deleted, inserted = store.replace_document(doc, chunks, vectors)

            report.documents_indexed += 1
            report.chunks_written += inserted
            report.chunks_deleted += deleted
            report.total_tokens += sum(c.token_count for c in chunks)
            report.indexed.append(
                {
                    "doc_id": doc.doc_id,
                    "source_path": doc.source_path,
                    "department": doc.department,
                    "acl": list(doc.acl_roles),
                    "chunks": inserted,
                    "tokens": sum(c.token_count for c in chunks),
                    "version": version,
                    "embedding_ms": round(embedding_ms, 1),
                }
            )
            if progress:
                progress(
                    f"index  {doc.source_path} -> {inserted} chunks "
                    f"(v{version}, deleted {deleted})"
                )

        retired = store.retire_missing([d.source_path for d in documents])
        report.documents_retired = len(retired)
        store.set_meta("last_ingest_at", datetime.now(timezone.utc).isoformat())
        store.set_meta("corpus_root", str(settings.data_dir))
        store.set_meta("chunk_size", str(settings.chunk_size))
        store.set_meta("chunk_overlap", str(settings.chunk_overlap))
        store.set_meta("chunker_version", str(CHUNKER_VERSION))

    report.duration_ms = (time.perf_counter() - started) * 1000
    return report
