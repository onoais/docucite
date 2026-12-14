import uuid
from typing import Any

from docucite.domain.entities import Chunk, Document, DocumentVersion, RetrievedChunk
from docucite.domain.errors import StorageError

_SAVE_DOCUMENT = """
INSERT INTO documents (id, title, source_name, mime) VALUES ($1, $2, $3, $4)
"""

_SAVE_VERSION = """
INSERT INTO document_versions (id, document_id, sha256, version) VALUES ($1, $2, $3, $4)
"""

_SAVE_CHUNK = """
INSERT INTO chunks (id, document_version_id, ordinal, parent_ordinal, section_path, page,
                    content, token_count, content_hash, embedding)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::vector)
"""

_VECTOR_SEARCH = """
SELECT c.id, c.document_version_id, c.ordinal, c.parent_ordinal, c.section_path, c.page,
       c.content, c.token_count, c.content_hash,
       1 - (c.embedding <=> $1::vector) AS score,
       d.title
FROM chunks c
JOIN document_versions v ON v.id = c.document_version_id
JOIN documents d ON d.id = v.document_id
{filters}
ORDER BY c.embedding <=> $1::vector
LIMIT $2
"""

_FULLTEXT_SEARCH = """
SELECT c.id, c.document_version_id, c.ordinal, c.parent_ordinal, c.section_path, c.page,
       c.content, c.token_count, c.content_hash,
       ts_rank(c.tsv, plainto_tsquery('simple', $1)) AS score,
       d.title
FROM chunks c
JOIN document_versions v ON v.id = c.document_version_id
JOIN documents d ON d.id = v.document_id
WHERE c.tsv @@ plainto_tsquery('simple', $1)
{filters}
ORDER BY score DESC
LIMIT $2
"""

_GET_MANY = """
SELECT id, document_version_id, ordinal, parent_ordinal, section_path, page,
       content, token_count, content_hash
FROM chunks WHERE id = ANY($1::uuid[])
"""


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"


def _build_filters(filters: dict[str, Any] | None, *, start_index: int) -> tuple[str, list[Any]]:
    if not filters:
        return "", []
    clauses: list[str] = []
    params: list[Any] = []
    for column, value in filters.items():
        params.append(value)
        clauses.append(f"d.{column} = ${start_index + len(params) - 1}")
    return " AND " + " AND ".join(clauses), params


def _row_to_retrieved(row: Any) -> RetrievedChunk:
    chunk = Chunk(
        id=row["id"],
        document_version_id=row["document_version_id"],
        ordinal=row["ordinal"],
        parent_ordinal=row["parent_ordinal"],
        section_path=row["section_path"],
        page=row["page"],
        content=row["content"],
        token_count=row["token_count"],
        content_hash=row["content_hash"],
        document_title=row["title"],
    )
    return RetrievedChunk(chunk=chunk, score=float(row["score"]))


class PostgresRepository:
    """Document + chunk repository backed by PostgreSQL/pgvector.

    Accepts an asyncpg-compatible pool (anything exposing `acquire()` as an async
    context manager returning a connection with `fetch`/`fetchrow`/`execute`).
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def save(
        self,
        document: Document,
        version: DocumentVersion,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise StorageError("chunks and embeddings length mismatch")
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute(
                _SAVE_DOCUMENT, document.id, document.title, document.source_name, document.mime
            )
            await connection.execute(
                _SAVE_VERSION, version.id, version.document_id, version.sha256, version.version
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                await connection.execute(
                    _SAVE_CHUNK,
                    chunk.id,
                    chunk.document_version_id,
                    chunk.ordinal,
                    chunk.parent_ordinal,
                    chunk.section_path,
                    chunk.page,
                    chunk.content,
                    chunk.token_count,
                    chunk.content_hash,
                    _vector_literal(embedding),
                )

    async def find_version_by_hash(self, document_id: str, sha256: str) -> DocumentVersion | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT id, document_id, sha256, version FROM document_versions "
                "WHERE document_id = $1 AND sha256 = $2",
                uuid.UUID(document_id),
                sha256,
            )
        if row is None:
            return None
        return DocumentVersion(
            id=row["id"],
            document_id=row["document_id"],
            sha256=row["sha256"],
            version=row["version"],
        )

    async def find_by_id(self, document_id: str) -> tuple[Document, list[DocumentVersion]] | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT id, title, source_name, mime, created_at FROM documents WHERE id = $1",
                uuid.UUID(document_id),
            )
            if row is None:
                return None
            versions = await connection.fetch(
                "SELECT id, document_id, sha256, version FROM document_versions "
                "WHERE document_id = $1 ORDER BY version",
                uuid.UUID(document_id),
            )
        document = Document(
            id=row["id"],
            title=row["title"],
            source_name=row["source_name"],
            mime=row["mime"],
            created_at=row["created_at"],
        )
        return document, [
            DocumentVersion(
                id=v["id"], document_id=v["document_id"], sha256=v["sha256"], version=v["version"]
            )
            for v in versions
        ]

    async def list_all(self) -> list[Document]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                "SELECT id, title, source_name, mime, created_at FROM documents ORDER BY created_at"
            )
        return [
            Document(
                id=r["id"],
                title=r["title"],
                source_name=r["source_name"],
                mime=r["mime"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def vector_search(
        self, embedding: list[float], *, limit: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievedChunk]:
        filter_sql, filter_params = _build_filters(filters, start_index=3)
        query = _VECTOR_SEARCH.format(filters=filter_sql)
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(query, _vector_literal(embedding), limit, *filter_params)
        return [_row_to_retrieved(r) for r in rows]

    async def fulltext_search(
        self, query: str, *, limit: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievedChunk]:
        filter_sql, filter_params = _build_filters(filters, start_index=3)
        sql = _FULLTEXT_SEARCH.format(filters=filter_sql)
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(sql, query, limit, *filter_params)
        return [_row_to_retrieved(r) for r in rows]

    async def get_many(self, chunk_ids: list[str]) -> list[Chunk]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(_GET_MANY, [uuid.UUID(cid) for cid in chunk_ids])
        return [
            Chunk(
                id=r["id"],
                document_version_id=r["document_version_id"],
                ordinal=r["ordinal"],
                parent_ordinal=r["parent_ordinal"],
                section_path=r["section_path"],
                page=r["page"],
                content=r["content"],
                token_count=r["token_count"],
                content_hash=r["content_hash"],
            )
            for r in rows
        ]
