"""Integration tests against real PostgreSQL/pgvector and Redis.

Skipped automatically when the services are unreachable (e.g. local runs
without docker compose); CI always provides both.
"""

import os
import uuid

import pytest

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://docucite:docucite@localhost:5432/docucite"
)
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

pytestmark = pytest.mark.integration


async def _postgres_available() -> bool:
    try:
        import asyncpg

        connection = await asyncpg.connect(dsn=DATABASE_URL, timeout=2)
        await connection.close()
        return True
    except Exception:
        return False


async def _redis_available() -> bool:
    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(REDIS_URL, socket_timeout=2)
        await client.ping()
        await client.aclose()
        return True
    except Exception:
        return False


@pytest.fixture()
async def pool():
    import asyncpg

    if not await _postgres_available():
        pytest.skip("PostgreSQL is not reachable")
    pool = await asyncpg.create_pool(dsn=DATABASE_URL, min_size=1, max_size=2)
    async with pool.acquire() as connection:
        await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with open("migrations/001_init.sql", encoding="utf-8") as handle:  # noqa: ASYNC230
            await connection.execute(handle.read())
    yield pool
    await pool.close()


@pytest.fixture()
async def redis_client():
    import redis.asyncio as aioredis

    if not await _redis_available():
        pytest.skip("Redis is not reachable")
    client = aioredis.from_url(REDIS_URL)
    yield client
    await client.aclose()


def _document():
    from docucite.domain.entities import Document, DocumentVersion

    document = Document(
        id=uuid.uuid4(), title=f"it-{uuid.uuid4()}", source_name="it.pdf", mime="application/pdf"
    )
    version = DocumentVersion(
        id=uuid.uuid4(), document_id=document.id, sha256=uuid.uuid4().hex, version=1
    )
    return document, version


def _chunk(version_id: uuid.UUID, ordinal: int, content: str):
    from docucite.domain.entities import Chunk

    return Chunk(
        id=uuid.uuid4(),
        document_version_id=version_id,
        ordinal=ordinal,
        parent_ordinal=0,
        section_path="",
        page=ordinal + 1,
        content=content,
        token_count=len(content.split()),
        content_hash=uuid.uuid4().hex,
    )


def _vector(seed: float) -> list[float]:
    return [seed] * 1536


class TestPostgresRepository:
    async def test_save_then_read_back(self, pool) -> None:
        from docucite.adapters.persistence.postgres_repository import PostgresRepository

        repository = PostgresRepository(pool)
        document, version = _document()
        chunks = [
            _chunk(version.id, 0, "the refund window is 30 days"),
            _chunk(version.id, 1, "shipping takes 5 days"),
        ]
        await repository.save(document, version, chunks, [_vector(0.1), _vector(0.2)])

        found = await repository.find_by_id(str(document.id))
        assert found is not None
        assert found[0].title == document.title
        assert len(found[1]) == 1

        by_hash = await repository.find_version_by_hash(str(document.id), version.sha256)
        assert by_hash is not None and by_hash.id == version.id
        assert await repository.find_version_by_hash(str(document.id), "missing") is None

    async def test_vector_and_fulltext_search(self, pool) -> None:
        from docucite.adapters.persistence.postgres_repository import PostgresRepository

        repository = PostgresRepository(pool)
        document, version = _document()
        marker = f"zebrafin{uuid.uuid4().hex[:8]}"
        chunks = [
            _chunk(version.id, 0, f"the {marker} refund window"),
            _chunk(version.id, 1, "unrelated"),
        ]
        await repository.save(document, version, chunks, [_vector(0.01), _vector(0.9)])

        vector_hits = await repository.vector_search(_vector(0.01), limit=5)
        assert vector_hits

        fulltext_hits = await repository.fulltext_search(marker, limit=5)
        assert [hit.chunk.id for hit in fulltext_hits] == [chunks[0].id]

        filtered = await repository.fulltext_search(
            marker, limit=5, filters={"title": document.title}
        )
        assert filtered
        assert await repository.fulltext_search(marker, limit=5, filters={"title": "nope"}) == []

        fetched = await repository.get_many([str(chunks[0].id)])
        assert fetched[0].content.startswith("the ")


class TestRedisCache:
    async def test_embedding_cache_roundtrip(self, redis_client) -> None:
        from docucite.adapters.llm.embedding import RedisEmbeddingCache

        cache = RedisEmbeddingCache(redis_client)
        key = RedisEmbeddingCache.key_for(uuid.uuid4().hex, "it")
        assert await cache.get(key) is None
        await cache.set(key, [0.5, 1.5], ttl_seconds=30)
        assert await cache.get(key) == [0.5, 1.5]
        await redis_client.delete(key)
