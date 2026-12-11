from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from permrag.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-./]*")


class EmbedderError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


class HashingEmbedder:
    """Signed feature hashing over words + bigrams. Deterministic, offline."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[str] = list(tokens)
        features.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
        vector = np.zeros(self.dim, dtype=np.float32)
        counts: dict[str, int] = {}
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            counts[feature] = counts.get(feature, 0) + 1
            vector[index] += sign * (1.0 + np.log(counts[feature]))
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class OnnxBgeEmbedder:
    """BGE-small-en-v1.5 via onnxruntime with CLS pooling."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_dir: Path,
        *,
        dim: int = 384,
        max_length: int = 512,
        batch_size: int = 32,
    ) -> None:
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not model_path.exists() or not tokenizer_path.exists():
            raise EmbedderError(
                f"Embedding model not found in {model_dir}. Run "
                "`python scripts/fetch_model.py` (or `permrag fetch-model`)."
            )
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover
            raise EmbedderError(
                "onnxruntime and tokenizers are required for the local embedder"
            ) from exc

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        self.dim = dim
        self.batch_size = batch_size
        self.max_length = max_length
        self.name = f"bge-small-en-v1.5-onnx-{dim}"

    def _encode(self, texts: Sequence[str], *, query: bool) -> np.ndarray:
        if query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        encoded = self.tokenizer.encode_batch(list(texts))
        input_ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        attention = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention,
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        outputs = self.session.run(None, feeds)
        hidden = outputs[0]
        # BGE uses the CLS token, not mean pooling.
        cls = hidden[:, 0, :].astype(np.float32)
        return _l2_normalise(cls)

    def _batched(self, texts: Sequence[str], *, query: bool) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            matrix = self._encode(batch, query=query)
            vectors.extend(np.split(matrix, len(batch), axis=0))
        return [v.reshape(-1) for v in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        return self._batched(texts, query=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._batched([text], query=True)[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    if settings.embedding_provider == "onnx":
        return OnnxBgeEmbedder(
            settings.embedding_model_dir,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
        )
    raise EmbedderError(f"Unknown embedding provider: {settings.embedding_provider}")
