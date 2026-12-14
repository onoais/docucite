"""Hybrid retrieval: vector + full-text searches fused with Reciprocal Rank Fusion."""

import asyncio
from dataclasses import dataclass

from docucite.domain.entities import RetrievedChunk
from docucite.ports.repositories import ChunkRepository, Embedder


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]], *, k: int = 60
) -> list[RetrievedChunk]:
    """Fuse ranked lists: score = sum over lists of 1 / (k + rank).

    Rank starts at 1. Chunks keep the best original score seen, for display only;
    ordering is decided purely by the fused RRF score (deterministic tie-break on id).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    fused: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            key = str(item.chunk.id)
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + position)
            if key not in best or item.score > best[key].score:
                best[key] = item
    ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    return [
        RetrievedChunk(chunk=best[key].chunk, score=score, rank=index)
        for index, (key, score) in enumerate(ordered, start=1)
    ]


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    top_k: int = 8
    candidates: int = 30
    rrf_k: int = 60


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    vector_ranked: list[RetrievedChunk]
    fulltext_ranked: list[RetrievedChunk]


class HybridRetriever:
    def __init__(
        self, chunks: ChunkRepository, embedder: Embedder, config: RetrievalConfig | None = None
    ) -> None:
        self._chunks = chunks
        self._embedder = embedder
        self._config = config or RetrievalConfig()

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict | None = None,
        use_hybrid: bool = True,
    ) -> RetrievalResult:
        limit = top_k or self._config.top_k
        candidates = max(limit, self._config.candidates)
        [embedding] = await self._embedder.embed([query])

        vector_task = self._chunks.vector_search(embedding, limit=candidates, filters=filters)
        if use_hybrid:
            fulltext_task = self._chunks.fulltext_search(query, limit=candidates, filters=filters)
            vector_ranked, fulltext_ranked = await asyncio.gather(vector_task, fulltext_task)
            fused = reciprocal_rank_fusion([vector_ranked, fulltext_ranked], k=self._config.rrf_k)
        else:
            vector_ranked = await vector_task
            fulltext_ranked = []
            fused = reciprocal_rank_fusion([vector_ranked], k=self._config.rrf_k)
        return RetrievalResult(
            chunks=fused[:limit], vector_ranked=vector_ranked, fulltext_ranked=fulltext_ranked
        )
