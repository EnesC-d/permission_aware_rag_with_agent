from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from permrag.models import RetrievedChunk


class PermRAGRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Any
    embedder: Any
    roles: tuple[str, ...]
    tenant_id: str
    k: int = 5
    min_score: float | None = None
    mode: str = "vector"
    candidate_k: int = 20

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        vector = self.embedder.embed_query(query)
        if self.mode == "hybrid":
            chunks = self.store.search_hybrid(
                query,
                vector,
                k=self.k,
                roles=list(self.roles),
                tenant_id=self.tenant_id,
                candidate_k=self.candidate_k,
                min_score=self.min_score,
            )
        else:
            chunks = self.store.search(
                vector,
                k=self.k,
                roles=list(self.roles),
                tenant_id=self.tenant_id,
                min_score=self.min_score,
            )
        return [to_document(chunk) for chunk in chunks]


def to_document(chunk: RetrievedChunk) -> Document:
    return Document(
        page_content=chunk.text,
        metadata={
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "source": chunk.source_path,
            "title": chunk.title,
            "chunk_index": chunk.chunk_index,
            "section": chunk.heading_path,
            "token_count": chunk.token_count,
            "score": chunk.score,
            "channels": list(chunk.channels),
            "vector_score": float(chunk.vector_score or 0.0),
            "keyword_score": float(chunk.keyword_score or 0.0),
            "exact_score": float(chunk.exact_score or 0.0),
        },
    )


def from_document(document: Document) -> RetrievedChunk:
    metadata = document.metadata
    return RetrievedChunk(
        chunk_id=str(metadata["chunk_id"]),
        doc_id=str(metadata["doc_id"]),
        source_path=str(metadata["source"]),
        title=str(metadata.get("title", "")),
        chunk_index=int(metadata.get("chunk_index", 0)),
        heading_path=str(metadata.get("section", "")),
        text=document.page_content,
        token_count=int(metadata.get("token_count", 0)),
        score=float(metadata.get("score", 0.0)),
        vector_score=float(metadata.get("vector_score") or 0.0),
        keyword_score=float(metadata.get("keyword_score") or 0.0),
        exact_score=float(metadata.get("exact_score") or 0.0),
        channels=tuple(metadata.get("channels") or ()),
    )
