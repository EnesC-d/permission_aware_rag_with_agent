from __future__ import annotations

from collections import Counter

from permrag.config import PROJECT_ROOT
from permrag.ingest.loader import ALLOWED_ROLES, load_corpus


def test_demo_corpus_is_complete():
    docs = load_corpus(PROJECT_ROOT / "data" / "corpus")
    assert len(docs) == 18

    counts = Counter(d.department for d in docs)
    assert counts == {"public": 6, "engineering": 6, "hr": 6}

    assert len({d.doc_id for d in docs}) == len(docs)
    assert len({d.source_path for d in docs}) == len(docs)


def test_every_document_has_a_valid_acl():
    docs = load_corpus(PROJECT_ROOT / "data" / "corpus")
    for doc in docs:
        assert doc.acl_roles
        assert set(doc.acl_roles) <= set(ALLOWED_ROLES)
        assert doc.content_hash
        assert doc.body


def test_incident_response_is_shared_between_engineering_and_hr():
    docs = {d.source_path: d for d in load_corpus(PROJECT_ROOT / "data" / "corpus")}
    doc = docs["engineering/incident-response.md"]
    assert set(doc.acl_roles) == {"engineering", "hr"}
    assert doc.department == "engineering"
