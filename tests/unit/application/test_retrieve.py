import uuid

import pytest

from docucite.application.retrieve import (
    HybridRetriever,
    RetrievalConfig,
    reciprocal_rank_fusion,
)
from docucite.domain.entities import Chunk, RetrievedChunk


def _chunk(cid: str) -> Chunk:
    return Chunk(
        id=uuid.UUID(cid),
        document_version_id=uuid.uuid4(),
        ordinal=0,
        parent_ordinal=0,
        section_path="",
        page=1,
        content="c",
        token_count=1,
        content_hash="h",
    )


A = "00000000-0000-0000-0000-00000000000a"
B = "00000000-0000-0000-0000-00000000000b"
C = "00000000-0000-0000-0000-00000000000c"


class TestRrf:
    def test_single_list_preserves_order(self) -> None:
        ranking = [RetrievedChunk(_chunk(A), 0.9), RetrievedChunk(_chunk(B), 0.8)]
        fused = reciprocal_rank_fusion([ranking], k=60)
        assert [str(r.chunk.id) for r in fused] == [A, B]

    def test_item_in_both_lists_wins(self) -> None:
        list_a = [RetrievedChunk(_chunk(A), 0.9), RetrievedChunk(_chunk(B), 0.8)]
        list_b = [RetrievedChunk(_chunk(B), 0.5), RetrievedChunk(_chunk(C), 0.4)]
        fused = reciprocal_rank_fusion([list_a, list_b], k=60)
        assert str(fused[0].chunk.id) == B

    def test_ranks_are_sequential_from_one(self) -> None:
        fused = reciprocal_rank_fusion(
            [[RetrievedChunk(_chunk(A), 1.0), RetrievedChunk(_chunk(B), 0.5)]], k=60
        )
        assert [r.rank for r in fused] == [1, 2]

    def test_tie_break_deterministic_by_id(self) -> None:
        def rankings() -> list[list[RetrievedChunk]]:
            return [
                [RetrievedChunk(_chunk(A), 1.0), RetrievedChunk(_chunk(B), 1.0)],
                [RetrievedChunk(_chunk(B), 1.0), RetrievedChunk(_chunk(A), 1.0)],
            ]

        first = reciprocal_rank_fusion(rankings(), k=60)
        # Same fused RRF score for A and B -> tie broken by id, independent of list order.
        assert [str(r.chunk.id) for r in first] == [A, B]

    def test_keeps_best_raw_score_for_thresholding(self) -> None:
        list_a = [RetrievedChunk(_chunk(A), 0.2)]
        list_b = [RetrievedChunk(_chunk(A), 0.9)]
        fused = reciprocal_rank_fusion([list_a, list_b], k=60)
        assert fused[0].score == 0.9

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            reciprocal_rank_fusion([], k=0)

    def test_empty(self) -> None:
        assert reciprocal_rank_fusion([], k=60) == []


class _FakeEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    @property
    def dimensions(self) -> int:
        return 2


class _FakeChunkRepo:
    def __init__(self) -> None:
        self.vector_calls: list[tuple[int, dict | None]] = []
        self.fulltext_calls: list[tuple[str, int, dict | None]] = []

    async def vector_search(self, embedding, *, limit, filters=None):
        self.vector_calls.append((limit, filters))
        return [RetrievedChunk(_chunk(A), 0.9), RetrievedChunk(_chunk(B), 0.5)]

    async def fulltext_search(self, query, *, limit, filters=None):
        self.fulltext_calls.append((query, limit, filters))
        return [RetrievedChunk(_chunk(B), 0.7), RetrievedChunk(_chunk(C), 0.3)]

    async def get_many(self, chunk_ids):
        return []


class TestHybridRetriever:
    async def test_hybrid_fuses_both(self) -> None:
        repo = _FakeChunkRepo()
        retriever = HybridRetriever(repo, _FakeEmbedder(), RetrievalConfig(top_k=2, candidates=10))
        result = await retriever.retrieve("q", filters={"title": "X"})
        assert len(result.chunks) == 2
        assert str(result.chunks[0].chunk.id) == B
        assert repo.fulltext_calls[0] == ("q", 10, {"title": "X"})
        assert repo.vector_calls[0] == (10, {"title": "X"})

    async def test_vector_only(self) -> None:
        repo = _FakeChunkRepo()
        retriever = HybridRetriever(repo, _FakeEmbedder(), RetrievalConfig(top_k=1))
        result = await retriever.retrieve("q", use_hybrid=False)
        assert repo.fulltext_calls == []
        assert result.fulltext_ranked == []
        assert str(result.chunks[0].chunk.id) == A

    async def test_candidates_at_least_top_k(self) -> None:
        repo = _FakeChunkRepo()
        retriever = HybridRetriever(repo, _FakeEmbedder(), RetrievalConfig(top_k=50, candidates=10))
        await retriever.retrieve("q")
        assert repo.vector_calls[0][0] == 50
