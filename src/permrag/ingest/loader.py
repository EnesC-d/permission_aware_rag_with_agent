from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterator

import yaml

from permrag.models import ALLOWED_DEPARTMENTS, ALLOWED_ROLES, SourceDocument
_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.DOTALL)


class CorpusError(ValueError):
    pass


def _parse_front_matter(text: str, path: Path) -> tuple[dict, str]:
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        raise CorpusError(
            f"{path}: missing YAML front matter (--- block at the top of the file)"
        )
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise CorpusError(f"{path}: invalid YAML front matter: {exc}") from exc
    if not isinstance(meta, dict):
        raise CorpusError(f"{path}: front matter must be a mapping")
    body = text[match.end() :].replace("\r\n", "\n").strip()
    return meta, body


def _normalise_roles(raw: object, path: Path) -> tuple[str, ...]:
    if isinstance(raw, str):
        roles = [raw]
    elif isinstance(raw, (list, tuple)):
        roles = [str(r) for r in raw]
    else:
        raise CorpusError(f"{path}: 'acl' must be a string or list of strings")
    roles = [r.strip().lower() for r in roles if str(r).strip()]
    if not roles:
        raise CorpusError(f"{path}: 'acl' cannot be empty")
    unknown = sorted(set(roles) - set(ALLOWED_ROLES))
    if unknown:
        raise CorpusError(f"{path}: unknown ACL roles {unknown}")
    if len(set(roles)) != len(roles):
        raise CorpusError(f"{path}: duplicate ACL roles {roles}")
    return tuple(roles)


def load_document(path: Path, corpus_root: Path) -> SourceDocument:
    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_front_matter(raw, path)
    if not body:
        raise CorpusError(f"{path}: empty document body")

    department = str(meta.get("department", "")).strip().lower()
    if department not in ALLOWED_DEPARTMENTS:
        raise CorpusError(
            f"{path}: 'department' must be one of {ALLOWED_DEPARTMENTS}, got {department!r}"
        )

    acl_roles = _normalise_roles(meta.get("acl"), path)
    title = str(meta.get("title", "")).strip() or path.stem.replace("-", " ").title()
    owner = str(meta.get("owner", "")).strip()

    relative = path.relative_to(corpus_root).as_posix()
    stem = path.stem
    doc_id = str(meta.get("doc_id", "")).strip() or f"{department}:{stem}"
    tenant_id = str(meta.get("tenant_id", "acme")).strip() or "acme"
    content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()

    return SourceDocument(
        doc_id=doc_id,
        source_path=relative,
        title=title,
        department=department,
        acl_roles=acl_roles,
        owner=owner,
        body=body,
        content_hash=content_hash,
        tenant_id=tenant_id,
    )


def iter_markdown(corpus_root: Path) -> Iterator[Path]:
    if not corpus_root.exists():
        raise CorpusError(f"Corpus directory does not exist: {corpus_root}")
    yield from sorted(corpus_root.rglob("*.md"))


def load_corpus(corpus_root: Path) -> list[SourceDocument]:
    documents: list[SourceDocument] = []
    seen_ids: dict[str, str] = {}
    for path in iter_markdown(corpus_root):
        doc = load_document(path, corpus_root)
        if doc.doc_id in seen_ids:
            raise CorpusError(
                f"duplicate doc_id {doc.doc_id!r}: {seen_ids[doc.doc_id]} and {doc.source_path}"
            )
        seen_ids[doc.doc_id] = doc.source_path
        documents.append(doc)
    if not documents:
        raise CorpusError(f"No markdown files found under {corpus_root}")
    return documents
