from __future__ import annotations

import numpy as np
import pytest

from permrag.ingest.embedder import HashingEmbedder
from permrag.models import Chunk, SourceDocument
from permrag.rag.langchain_retriever import PermRAGRetriever, from_document

pytestmark = pytest.mark.integration


def _seed(store):
    doc = SourceDocument(
        doc_id="eng:runbook",
        source_path="engineering/runbook.md",
        title="Runbook",
        department="engineering",
        acl_roles=("engineering",),
        owner="platform",
        body="body",
        content_hash="hash-1",
    )
    chunks = [
        Chunk(
            chunk_id="eng:runbook-0",
            doc_id=doc.doc_id,
            chunk_index=0,
            heading_path="Runbook",
            text="deployment rollback procedure",
            token_count=3,
            content_hash="c0",
        )
    ]
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0
    store.replace_document(doc, chunks, [vector])


def test_retriever_binds_roles_at_construction(store):
    _seed(store)
    embedder = HashingEmbedder(384)

    denied = PermRAGRetriever(
        store=store,
        embedder=embedder,
        roles=("hr",),
        tenant_id="acme",
        k=5,
        min_score=None,
    )
    assert denied.invoke("deployment rollback") == []

    allowed = PermRAGRetriever(
        store=store,
        embedder=embedder,
        roles=("engineering",),
        tenant_id="acme",
        k=5,
        min_score=None,
    )
    documents = allowed.invoke("deployment rollback")
    assert len(documents) == 1
    assert documents[0].metadata["chunk_id"] == "eng:runbook-0"
    assert documents[0].metadata["source"] == "engineering/runbook.md"

    roundtrip = from_document(documents[0])
    assert roundtrip.text == "deployment rollback procedure"
    assert roundtrip.chunk_id == "eng:runbook-0"
    assert roundtrip.source_path == "engineering/runbook.md"
