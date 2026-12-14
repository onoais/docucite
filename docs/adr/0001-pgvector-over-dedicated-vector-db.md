# ADR 0001 - pgvector instead of a dedicated vector database

- Status: accepted
- Date: 2026-12-14

## Context

The service needs vector similarity search over chunk embeddings, plus
relational metadata (documents, versions, chunks) and keyword search.

Candidates: pgvector in PostgreSQL, Chroma, Qdrant, Weaviate.

## Decision

Use PostgreSQL 16 with the pgvector extension (HNSW index, cosine ops).

## Consequences

- One datastore holds documents, versions, chunks, embeddings, full-text
  (tsvector) and eval runs - no cross-store consistency problems, one backup.
- Hybrid retrieval (vector + full-text) runs inside a single database with a
  shared WHERE clause for metadata filters.
- At very large scale (> tens of millions of chunks) a dedicated vector engine
  may win; the `ChunkRepository` port makes that swap a pure adapter change.
- Costs: HNSW index build is slower than an in-memory engine, and pgvector
  tuning (ef_search, maintenance_work_mem) becomes an operational concern.
