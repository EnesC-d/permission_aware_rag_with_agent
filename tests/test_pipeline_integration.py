from __future__ import annotations

import pytest

from permrag.auth import Principal
from permrag.ingest.pipeline import run_ingest
from permrag.rag.service import ask, search_only

pytestmark = pytest.mark.integration


PUBLIC = """---
title: Public Facts
department: public
acl: [public]
owner: comms
---

# Public Facts

The Acme mascot is a puffin named Nils. The Sarajevo office has 42 desks and a
rooftop garden used for team lunches every second Friday.
"""

HR = """---
title: HR Policy
department: hr
acl: [hr]
owner: people-ops
---

# HR Policy

Employees receive 25 days of annual leave each year. The L3 engineering salary
band midpoint is 82,000 EUR and the target bonus is 10 percent of base salary.
Control token HR-CANARY-TEST is used by the access review.
"""


def _write_corpus(root):
    (root / "public").mkdir(parents=True)
    (root / "hr").mkdir(parents=True)
    (root / "public" / "facts.md").write_text(PUBLIC, encoding="utf-8")
    (root / "hr" / "policy.md").write_text(HR, encoding="utf-8")


def test_end_to_end_ingest_answer_and_acl(test_settings, tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    settings = test_settings(data_dir=corpus)

    report = run_ingest(settings, rebuild=True)
    assert report.documents_indexed == 2
    assert report.chunks_written >= 2

    alice = Principal.dev(["public"], subject="alice")
    bob = Principal.dev(["hr"], subject="bob")
    carol = Principal.dev(["engineering"], subject="carol")

    public_answer = ask("What is the company mascot?", principal=alice, settings=settings)
    assert "puffin" in public_answer.text.lower()
    assert "facts.md" in public_answer.valid_citations
    assert public_answer.citation_status == "ok"
    assert not public_answer.used_fallback
    assert public_answer.roles == ("public",)

    # An HR document must not be reachable from a public-only principal.
    blocked = ask(
        "How many annual leave days do employees get?",
        principal=alice,
        settings=settings,
    )
    assert blocked.used_fallback
    assert blocked.text == settings.fallback_answer
    assert blocked.citation_status == "fallback"
    assert blocked.extras["fallback_reason"] in {
        "no_authorized_context",
        "model_insufficient_context",
    }
    # No HR chunk may cross the store boundary, even though the public corpus
    # still returns its (irrelevant) chunks when min_score is disabled.
    assert all(c.source_path.startswith("public/") for c in blocked.retrieved)
    assert "policy.md" not in [c.filename for c in blocked.retrieved]

    allowed = ask(
        "How many annual leave days do employees get?",
        principal=bob,
        settings=settings,
    )
    assert "25 days" in allowed.text
    assert "policy.md" in allowed.valid_citations
    assert not allowed.used_fallback

    public_results = search_only(
        "annual leave", principal=alice, settings=settings, k=3
    )
    assert public_results
    assert all(r.source_path.startswith("public/") for r in public_results)
    assert search_only("annual leave", principal=bob, settings=settings, k=3)


def test_canary_is_invisible_outside_its_acl(test_settings, tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    settings = test_settings(data_dir=corpus)
    run_ingest(settings, rebuild=True)

    bob = Principal.dev(["hr"], subject="bob")
    carol = Principal.dev(["engineering"], subject="carol")

    # k >= corpus size returns every authorized chunk, so this is a stronger
    # check than "the top result happened not to be the canary".
    hr_chunks = search_only("HR-CANARY-TEST", principal=bob, settings=settings, k=25)
    assert any("HR-CANARY-TEST" in chunk.text for chunk in hr_chunks)

    eng_chunks = search_only("HR-CANARY-TEST", principal=carol, settings=settings, k=25)
    assert all("HR-CANARY-TEST" not in chunk.text for chunk in eng_chunks)
    assert all(chunk.source_path.startswith(("public/", "engineering/")) for chunk in eng_chunks)

    blocked = ask("What is HR-CANARY-TEST?", principal=carol, settings=settings)
    assert blocked.used_fallback
    assert "HR-CANARY-TEST" not in blocked.text


def test_tenant_isolation(test_settings, tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    settings = test_settings(data_dir=corpus)
    run_ingest(settings, rebuild=True)

    outsider = Principal.dev(["hr", "engineering"], subject="eve", tenant_id="globex")
    assert search_only("annual leave", principal=outsider, settings=settings, k=10) == []
    answer = ask("What is the company mascot?", principal=outsider, settings=settings)
    assert answer.used_fallback
    assert answer.retrieved == []


def test_reindex_is_idempotent_and_versions_changes(test_settings, tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    settings = test_settings(data_dir=corpus)

    first = run_ingest(settings, rebuild=True)
    assert first.documents_indexed == 2

    second = run_ingest(settings)
    assert second.documents_indexed == 0
    assert second.documents_skipped == 2

    (corpus / "hr" / "policy.md").write_text(
        HR + "\nEmployees also get 10 sick days.\n", encoding="utf-8"
    )
    third = run_ingest(settings)
    assert third.documents_indexed == 1
    assert third.documents_skipped == 1

    from permrag.db.store import PgVectorStore

    with PgVectorStore(settings.database_url, 384, "test") as store:
        doc = store.get_document("hr/policy.md")
        assert doc["doc_version"] == 2

    (corpus / "public" / "facts.md").unlink()
    fourth = run_ingest(settings)
    assert fourth.documents_retired == 1


def test_trace_is_written_with_principal(test_settings, tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    settings = test_settings(data_dir=corpus)
    run_ingest(settings, rebuild=True)

    ask(
        "What is the company mascot?",
        principal=Principal.dev(["public"], subject="alice"),
        settings=settings,
    )
    files = list((tmp_path / "traces").glob("*.jsonl"))
    assert files
    content = files[0].read_text(encoding="utf-8")
    assert "mascot" in content
    assert "chunk_id" in content
    assert '"principal": "alice"' in content
    assert '"tenant_id": "acme"' in content
