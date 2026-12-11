from __future__ import annotations

from permrag.ingest.chunker import _window_starts, chunk_markdown


def test_window_starts_cover_document_with_overlap():
    assert _window_starts(480, 500, 75) == [0]
    assert _window_starts(700, 500, 75) == [0, 425]
    assert _window_starts(1000, 500, 75) == [0, 425, 850]


def test_chunks_are_stable_and_bounded():
    text = "# Title\n\n" + ("alpha beta gamma " * 400)
    first = chunk_markdown(text, doc_id="doc-1", chunk_size=200, chunk_overlap=50)
    second = chunk_markdown(text, doc_id="doc-1", chunk_size=200, chunk_overlap=50)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len(first) > 1
    assert all(c.token_count <= 200 for c in first)
    assert all(c.doc_id == "doc-1" for c in first)
    assert [c.chunk_index for c in first] == list(range(len(first)))


def test_heading_path_is_recorded():
    text = (
        "# Handbook\n\nIntroduction text. " * 1
        + "\n## Security\n\n"
        + ("passwords and badges " * 120)
        + "\n## Travel\n\n"
        + ("trains and hotels " * 120)
    )
    chunks = chunk_markdown(text, doc_id="doc-2", chunk_size=160, chunk_overlap=30)
    paths = {c.heading_path for c in chunks}
    assert "Handbook" in paths
    assert any("Security" in p for p in paths)
    assert any("Travel" in p for p in paths)
    assert "Travel" in " ".join(c.text for c in chunks)


def test_short_document_is_one_chunk():
    chunks = chunk_markdown("# A\n\nshort body", doc_id="d", chunk_size=500, chunk_overlap=75)
    assert len(chunks) == 1
    assert chunks[0].heading_path == "A"


def test_empty_text_returns_no_chunks():
    assert chunk_markdown("   \n", doc_id="d") == []
