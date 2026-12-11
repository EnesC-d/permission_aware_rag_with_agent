from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from permrag.config import PROJECT_ROOT
from permrag.models import Chunk

# tiktoken downloads its BPE file on first use; keep it inside the project so
# the demo is self-contained and repeatable offline.
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "tiktoken"))

import tiktoken  # noqa: E402

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_MIN_CHUNK_TOKENS = 40

# Bump when chunk boundaries change; ingestion refuses to mix versions.
CHUNKER_VERSION = 2


def get_encoding(name: str = "cl100k_base") -> "tiktoken.Encoding":
    return tiktoken.get_encoding(name)


def _heading_spans(text: str) -> list[tuple[int, str]]:
    """Return ``(char_offset, heading_path)`` for every heading in the text."""
    spans: list[tuple[int, str]] = []
    stack: list[tuple[int, str]] = []
    for match in _HEADING_RE.finditer(text):
        level = len(match.group(1))
        title = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        spans.append((match.start(), " > ".join(t for _, t in stack)))
    return spans


def _heading_at(spans: list[tuple[int, str]], char_offset: int) -> str:
    current = ""
    for start, path in spans:
        if start <= char_offset:
            current = path
        else:
            break
    return current


def _window_starts(n_tokens: int, size: int, overlap: int) -> list[int]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than chunk size")
    if n_tokens <= size:
        return [0]
    step = size - overlap
    starts = list(range(0, n_tokens, step))
    # Drop a final window that would only contain a sliver; the preceding
    # window already covers its text.
    while len(starts) > 1 and n_tokens - starts[-1] < _MIN_CHUNK_TOKENS:
        starts.pop()
    return starts


def chunk_markdown(
    text: str,
    *,
    doc_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    enc = get_encoding(encoding_name)
    tokens = enc.encode(text)
    if not tokens:
        return []

    spans = _heading_spans(text)
    chunks: list[Chunk] = []
    for index, start in enumerate(_window_starts(len(tokens), chunk_size, chunk_overlap)):
        window = tokens[start : start + chunk_size]
        chunk_text = enc.decode(window).strip()
        if not chunk_text:
            continue
        # Only the leading window needs the exact heading offset; decoding the
        # prefix is cheap for demo-sized documents and keeps IDs stable.
        char_offset = len(enc.decode(tokens[:start])) if start else 0
        heading_path = _heading_at(spans, char_offset)
        digest = hashlib.sha256(
            f"{doc_id}|{index}|{chunk_text}".encode("utf-8")
        ).hexdigest()
        chunks.append(
            Chunk(
                chunk_id=digest[:24],
                doc_id=doc_id,
                chunk_index=index,
                heading_path=heading_path,
                text=chunk_text,
                token_count=len(window),
                content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16],
            )
        )

    # A trailing sliver after aggressive overlap is noise, not knowledge.
    if len(chunks) > 1 and chunks[-1].token_count < _MIN_CHUNK_TOKENS:
        chunks.pop()
    return chunks


def chunk_file(
    path: Path,
    *,
    doc_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    return chunk_markdown(
        path.read_text(encoding="utf-8"),
        doc_id=doc_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=encoding_name,
    )
