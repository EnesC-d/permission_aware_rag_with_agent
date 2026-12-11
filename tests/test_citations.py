from __future__ import annotations

from permrag.models import RetrievedChunk
from permrag.rag.citations import (
    check_citations,
    extract_citations,
    strip_unknown_citations,
)


def _chunk(name: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=name,
        doc_id=name,
        source_path=f"public/{name}",
        title=name,
        chunk_index=0,
        heading_path="Root",
        text="text",
        token_count=1,
        score=1.0,
    )


def test_extracts_and_deduplicates_citations():
    text = "A fact [leave-policy.md]. Another [leave-policy.md] and [benefits.md]."
    assert extract_citations(text) == ["leave-policy.md", "benefits.md"]


def test_paths_are_reduced_to_basenames():
    assert extract_citations("See [hr/leave-policy.md].") == ["leave-policy.md"]


def test_unknown_citations_are_detected():
    retrieved = [_chunk("leave-policy.md")]
    valid, unknown = check_citations(
        "Supported [leave-policy.md]. Fabricated [made-up.md].", retrieved
    )
    assert valid == ["leave-policy.md"]
    assert unknown == ["made-up.md"]


def test_strip_unknown_citations_keeps_allowed_text():
    cleaned = strip_unknown_citations(
        "Keep [leave-policy.md] drop [made-up.md].", ["leave-policy.md"]
    )
    assert "leave-policy.md" in cleaned
    assert "made-up" not in cleaned
    assert "Keep" in cleaned
