import hashlib
import json
from typing import Protocol

import httpx

from docucite.config import Settings
from docucite.domain.errors import EmbeddingError

_KEY_PREFIX = "docucite:embedding:"


class EmbeddingCache(Protocol):
    async def get(self, key: str) -> list[float] | None: ...

    async def set(self, key: str, value: list[float], ttl_seconds: int) -> None: ...


class RedisEmbeddingCache:
    """Content-hash keyed cache so re-ingesting the same text never re-embeds."""

    def __init__(self, redis_client: object) -> None:
        self._redis = redis_client

    @staticmethod
    def key_for(text: str, model: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{_KEY_PREFIX}{model}:{digest}"

    async def get(self, key: str) -> list[float] | None:
        raw = await self._redis.get(key)  # type: ignore[attr-defined]
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: list[float], ttl_seconds: int) -> None:
        await self._redis.set(key, json.dumps(value), ex=ttl_seconds)  # type: ignore[attr-defined]


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=60)
        self._cache = cache

    @property
    def dimensions(self) -> int:
        return self._settings.embedding_dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        for index, text in enumerate(texts):
            cached = await self._cache_for(text)
            if cached is None:
                missing.append(index)
            else:
                results[index] = cached

        if missing:
            vectors = await self._request([texts[i] for i in missing])
            for index, vector in zip(missing, vectors, strict=True):
                results[index] = vector
                await self._store(texts[index], vector)
        return [vector for vector in results if vector is not None]

    async def _cache_for(self, text: str) -> list[float] | None:
        if self._cache is None:
            return None
        return await self._cache.get(
            RedisEmbeddingCache.key_for(text, self._settings.embedding_model)
        )

    async def _store(self, text: str, vector: list[float]) -> None:
        if self._cache is None:
            return
        await self._cache.set(
            RedisEmbeddingCache.key_for(text, self._settings.embedding_model),
            vector,
            self._settings.embedding_cache_ttl_seconds,
        )

    async def _request(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self._settings.embedding_model, "input": texts}
        if self._settings.embedding_dimensions:
            payload["dimensions"] = self._settings.embedding_dimensions
        try:
            response = await self._client.post(
                f"{self._settings.embedding_base_url.rstrip('/')}/embeddings",
                json=payload,
                headers={"Authorization": f"Bearer {self._settings.embedding_api_key}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"embedding request failed: {exc}") from exc
        body = response.json()
        data = sorted(body.get("data", []), key=lambda item: item["index"])
        if len(data) != len(texts):
            raise EmbeddingError(f"expected {len(texts)} embeddings, got {len(data)}")
        return [item["embedding"] for item in data]
