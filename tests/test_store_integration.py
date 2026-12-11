from __future__ import annotations

import numpy as np
import pytest

from permrag.db.store import StoreError
from permrag.models import Chunk, SourceDocument

pytestmark = pytest.mark.integration


def _doc(
    acl=("engineering",),
    doc_id="eng:runbook",
    path="engineering/runbook.md",
    tenant_id="acme",
):
    return SourceDocument(
        doc_id=doc_id,
        source_path=path,
        title="Runbook",
        department="engineering",
        acl_roles=acl,
        owner="platform",
        body="body",
        content_hash="hash-1",
        tenant_id=tenant_id,
    )


def _chunks(doc_id="eng:runbook"):
    return [
        Chunk(
            chunk_id=f"{doc_id}-0",
            doc_id=doc_id,
            chunk_index=0,
            heading_path="Runbook",
            text="deployment rollback procedure",
            token_count=3,
            content_hash="c0",
        ),
        Chunk(
            chunk_id=f"{doc_id}-1",
            doc_id=doc_id,
            chunk_index=1,
            heading_path="Runbook > Rollback",
            text="database migration procedure",
            token_count=3,
            content_hash="c1",
        ),
    ]


def _vectors():
    first = np.zeros(384, dtype=np.float32)
    first[0] = 1.0
    second = np.zeros(384, dtype=np.float32)
    second[1] = 1.0
    return [first, second]


def test_roundtrip_and_acl_prefilter(store):
    version, deleted, inserted = store.replace_document(_doc(), _chunks(), _vectors())
    assert (version, deleted, inserted) == (1, 0, 2)

    query = _vectors()[0]
    engineering = store.search(
        query, k=5, roles=["engineering"], tenant_id="acme"
    )
    assert [c.chunk_id for c in engineering] == ["eng:runbook-0", "eng:runbook-1"]

    # The critical property: unauthorized rows are not candidates.
    assert store.search(query, k=5, roles=["hr"], tenant_id="acme") == []
    assert store.search(query, k=5, roles=["public"], tenant_id="acme") == []
    assert store.search(query, k=5, roles=[], tenant_id="acme") == []
    assert store.search(query, k=5, roles=["engineering"], tenant_id="other") == []


def test_roles_are_mandatory(store):
    store.replace_document(_doc(), _chunks(), _vectors())
    with pytest.raises(StoreError):
        store.search(_vectors()[0], k=5, roles=None, tenant_id="acme")  # type: ignore[arg-type]


def test_reindex_replaces_chunks_atomically(store):
    store.replace_document(_doc(), _chunks(), _vectors())
    version, deleted, inserted = store.replace_document(_doc(), _chunks()[:1], _vectors()[:1])
    assert version == 2
    assert deleted == 2
    assert inserted == 1

    stats = store.stats()
    assert stats["documents"] == 1
    assert stats["chunks"] == 1


def test_retire_removes_document_from_search(store):
    store.replace_document(_doc(), _chunks(), _vectors())
    retired = store.retire_missing([])
    assert retired == ["eng:runbook"]
    assert (
        store.search(_vectors()[0], k=5, roles=["engineering"], tenant_id="acme")
        == []
    )


def test_hybrid_finds_exact_error_code_and_respects_acl(store):
    doc = _doc(doc_id="eng:migrations", path="engineering/migrations.md")
    chunks = [
        Chunk(
            chunk_id="eng:migrations-0",
            doc_id=doc.doc_id,
            chunk_index=0,
            heading_path="Migrations",
            text="The migration failed with E_DB_TIMEOUT after the thirty minute limit.",
            token_count=12,
            content_hash="m0",
        )
    ]
    vector = np.zeros(384, dtype=np.float32)
    vector[2] = 1.0
    store.replace_document(doc, chunks, [vector])

    query_vector = np.zeros(384, dtype=np.float32)
    query_vector[3] = 1.0
    results = store.search_hybrid(
        "E_DB_TIMEOUT",
        query_vector,
        k=5,
        roles=["engineering"],
        tenant_id="acme",
        min_score=0.0,
    )
    assert any("E_DB_TIMEOUT" in result.text for result in results)
    assert any("exact" in result.channels or "bm25" in result.channels for result in results)

    assert (
        store.search_hybrid(
            "E_DB_TIMEOUT",
            query_vector,
            k=5,
            roles=["hr"],
            tenant_id="acme",
            min_score=0.0,
        )
        == []
    )


def test_stats_counts_acl_roles(store):
    store.replace_document(_doc(acl=("engineering", "hr")), _chunks(), _vectors())
    stats = store.stats()
    assert stats["multi_role_chunks"] == 2
    assert stats["embedding_model"] == "test-hashing-384"
