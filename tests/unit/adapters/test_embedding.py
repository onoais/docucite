import json

import httpx
import pytest

from docucite.adapters.llm.embedding import OpenAICompatibleEmbedder, RedisEmbeddingCache
from docucite.config import Settings
from docucite.domain.errors import EmbeddingError


def _settings() -> Settings:
    return Settings(
        embedding_base_url="https://llm.test/v1",
        embedding_api_key="key",
        embedding_model="test-embed",
        embedding_dimensions=3,
    )


class FakeCache:
    def __init__(self) -> None:
        self.store: dict[str, list[float]] = {}
        self.hits = 0

    async def get(self, key: str) -> list[float] | None:
        value = self.store.get(key)
        if value is not None:
            self.hits += 1
        return value

    async def set(self, key: str, value: list[float], ttl_seconds: int) -> None:
        self.store[key] = value


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, tuple[str, int | None]] = {}

    async def get(self, key: str) -> str | None:
        return self.data[key][0] if key in self.data else None

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = (value, ex)


def _mock_transport(calls: list[list[str]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["input"])
        data = [
            {"index": i, "embedding": [float(i), 0.0, 0.0]} for i, _ in enumerate(body["input"])
        ]
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


class TestEmbedder:
    async def test_embeds_and_preserves_order(self) -> None:
        calls: list[list[str]] = []
        client = httpx.AsyncClient(transport=_mock_transport(calls))
        embedder = OpenAICompatibleEmbedder(_settings(), client=client)
        vectors = await embedder.embed(["a", "b"])
        assert vectors == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        assert calls == [["a", "b"]]

    async def test_empty_input(self) -> None:
        embedder = OpenAICompatibleEmbedder(_settings())
        assert await embedder.embed([]) == []

    async def test_cache_hits_skip_request(self) -> None:
        calls: list[list[str]] = []
        cache = FakeCache()
        client = httpx.AsyncClient(transport=_mock_transport(calls))
        embedder = OpenAICompatibleEmbedder(_settings(), client=client, cache=cache)

        await embedder.embed(["a", "b"])
        await embedder.embed(["a", "b"])
        assert calls == [["a", "b"]]  # second call served from cache
        assert cache.hits == 2

    async def test_partial_cache(self) -> None:
        calls: list[list[str]] = []
        cache = FakeCache()
        client = httpx.AsyncClient(transport=_mock_transport(calls))
        embedder = OpenAICompatibleEmbedder(_settings(), client=client, cache=cache)

        await embedder.embed(["a"])
        await embedder.embed(["a", "b"])
        assert calls == [["a"], ["b"]]

    async def test_http_error_raises(self) -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(500))
        client = httpx.AsyncClient(transport=transport)
        embedder = OpenAICompatibleEmbedder(_settings(), client=client)
        with pytest.raises(EmbeddingError):
            await embedder.embed(["a"])

    async def test_mismatched_count_raises(self) -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"data": []}))
        client = httpx.AsyncClient(transport=transport)
        embedder = OpenAICompatibleEmbedder(_settings(), client=client)
        with pytest.raises(EmbeddingError):
            await embedder.embed(["a"])

    def test_dimensions(self) -> None:
        assert OpenAICompatibleEmbedder(_settings()).dimensions == 3


class TestRedisEmbeddingCache:
    async def test_roundtrip(self) -> None:
        redis = FakeRedis()
        cache = RedisEmbeddingCache(redis)
        key = RedisEmbeddingCache.key_for("hello", "m")
        assert await cache.get(key) is None
        await cache.set(key, [1.0, 2.0], ttl_seconds=60)
        assert await cache.get(key) == [1.0, 2.0]
        assert redis.data[key][1] == 60

    def test_key_is_content_addressed(self) -> None:
        assert RedisEmbeddingCache.key_for("x", "m") == RedisEmbeddingCache.key_for("x", "m")
        assert RedisEmbeddingCache.key_for("x", "m") != RedisEmbeddingCache.key_for("y", "m")
        assert RedisEmbeddingCache.key_for("x", "m") != RedisEmbeddingCache.key_for("x", "n")
