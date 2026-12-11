from __future__ import annotations

import re
from collections.abc import Iterable

from permrag.models import RetrievedChunk

CITATION_RE = re.compile(r"\[([^\[\]\n]{1,160}?\.md)\]", re.IGNORECASE)


def extract_citations(text: str) -> list[str]:
    seen: set[str] = set()
    citations: list[str] = []
    for match in CITATION_RE.finditer(text):
        value = match.group(1).strip()
        # Models sometimes cite a path or add a section suffix; keep the basename.
        value = value.rsplit("/", 1)[-1]
        key = value.lower()
        if key not in seen:
            seen.add(key)
            citations.append(value)
    return citations


def check_citations(
    text: str, retrieved: Iterable[RetrievedChunk]
) -> tuple[list[str], list[str]]:
    """Return ``(valid, unknown)`` citation filenames, preserving order."""
    available = {chunk.filename.lower(): chunk.filename for chunk in retrieved}
    valid: list[str] = []
    unknown: list[str] = []
    for citation in extract_citations(text):
        key = citation.lower()
        if key in available:
            canonical = available[key]
            if canonical not in valid:
                valid.append(canonical)
        elif citation not in unknown:
            unknown.append(citation)
    return valid, unknown


def strip_unknown_citations(text: str, allowed: Iterable[str]) -> str:
    """Remove citations to files that were not retrieved (defensive cleanup)."""
    allowed_keys = {name.lower() for name in allowed}

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1).strip().rsplit("/", 1)[-1]
        return match.group(0) if name.lower() in allowed_keys else ""

    return CITATION_RE.sub(_replace, text).strip()
