-- DocuCite initial schema (PostgreSQL 16 + pgvector)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY,
    title       TEXT        NOT NULL,
    source_name TEXT        NOT NULL,
    mime        TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS document_versions (
    id          UUID PRIMARY KEY,
    document_id UUID        NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    sha256      TEXT        NOT NULL,
    version     INTEGER     NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    id                  UUID PRIMARY KEY,
    document_version_id UUID    NOT NULL REFERENCES document_versions (id) ON DELETE CASCADE,
    ordinal             INTEGER NOT NULL,
    parent_ordinal      INTEGER NOT NULL,
    section_path        TEXT    NOT NULL DEFAULT '',
    page                INTEGER,
    content             TEXT    NOT NULL,
    token_count         INTEGER NOT NULL,
    content_hash        TEXT    NOT NULL,
    embedding           vector(1536) NOT NULL,
    tsv                 tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin
    ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_version_idx
    ON chunks (document_version_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    id         UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    config     JSONB       NOT NULL,
    metrics    JSONB       NOT NULL
);
