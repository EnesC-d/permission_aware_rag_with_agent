from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from permrag.ingest.embedder import HashingEmbedder, OnnxBgeEmbedder


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(128)
    first = embedder.embed_query("parental leave policy")
    second = embedder.embed_query("parental leave policy")
    assert first.shape == (128,)
    assert np.allclose(first, second)
    assert np.isclose(np.linalg.norm(first), 1.0, atol=1e-5)


def test_hashing_embedder_prefers_related_text():
    embedder = HashingEmbedder(512)
    document = embedder.embed_documents(["parental leave policy and benefits"])[0]
    related = embedder.embed_query("parental leave")
    unrelated = embedder.embed_query("database migration rollback")
    assert float(document @ related) > float(document @ unrelated)


def test_onnx_embedder_produces_384d_unit_vectors():
    model_dir = Path(".cache/models/bge-small-en-v1.5")
    if not (model_dir / "model.onnx").exists():
        pytest.skip("local ONNX model not downloaded")
    embedder = OnnxBgeEmbedder(model_dir, dim=384, batch_size=2)
    vectors = embedder.embed_documents(["parental leave", "database migration"])
    query = embedder.embed_query("How long is parental leave?")
    assert len(vectors) == 2
    assert all(v.shape == (384,) for v in vectors)
    assert abs(float(np.linalg.norm(query)) - 1.0) < 1e-4
    # BGE-small should rank the parental-leave passage above the DB passage.
    assert float(query @ vectors[0]) > float(query @ vectors[1])
