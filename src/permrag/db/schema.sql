-- PermRAG schema. The vector dimension is templated at runtime from
-- settings.embedding_dim.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS index_meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    source_path   TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL,
    department    TEXT NOT NULL,
    owner         TEXT NOT NULL DEFAULT '',
    acl_roles     TEXT[] NOT NULL,
    tenant_id     TEXT NOT NULL DEFAULT 'acme',
    doc_version   INTEGER NOT NULL DEFAULT 1,
    content_hash  TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at    TIMESTAMPTZ,
    CONSTRAINT documents_acl_roles_nonempty CHECK (cardinality(acl_roles) > 0)
);

-- Migration for older indexes.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'acme';

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    heading_path  TEXT NOT NULL DEFAULT '',
    text          TEXT NOT NULL,
    token_count   INTEGER NOT NULL,
    embedding     vector({dim}) NOT NULL,
    -- Denormalised ACL snapshot. Filtered before ranking, so unauthorised
    -- rows never reach the application.
    acl_roles     TEXT[] NOT NULL,
    content_hash  TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, chunk_index)
);

-- Keyword channel. 'simple' keeps error codes and acronyms intact instead of
-- stemming them into something the corpus never contains.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED;

CREATE INDEX IF NOT EXISTS documents_department_idx ON documents (department);
CREATE INDEX IF NOT EXISTS documents_tenant_idx ON documents (tenant_id);
CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_acl_roles_gin ON chunks USING gin (acl_roles);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
