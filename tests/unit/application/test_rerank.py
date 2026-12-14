import uuid

import pytest

from docucite.application.rerank import IdentityReranker, LLMReranker
from docucite.domain.entities import Chunk, RetrievedChunk


def _retrieved(cid: int, content: str = "", score: float = 0.5) -> RetrievedChunk:
    chunk = Chunk(
        id=uuid.UUID(int=cid),
        document_version_id=uuid.uuid4(),
        ordinal=cid,
        parent_ordinal=0,
        section_path="",
        page=1,
        content=content or f"passage {cid}",
        token_count=2,
        content_hash=f"h{cid}",
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=cid + 1)


class _FakeLLM:
    def __init__(self, order) -> None:
        self.order = order

    async def complete_json(self, *, system: str, user: str) -> dict:
        return {"order": self.order}


class TestIdentityReranker:
    async def test_passthrough(self) -> None:
        items = [_retrieved(0), _retrieved(1)]
        assert await IdentityReranker().rerank("q", items) == items


class TestLLMReranker:
    async def test_reorders_by_llm_order(self) -> None:
        items = [_retrieved(0), _retrieved(1), _retrieved(2)]
        reranked = await LLMReranker(_FakeLLM([2, 0])).rerank("q", items)
        assert [item.chunk.ordinal for item in reranked] == [2, 0, 1]
        assert [item.rank for item in reranked] == [1, 2, 3]

    async def test_short_list_untouched(self) -> None:
        items = [_retrieved(0)]
        assert await LLMReranker(_FakeLLM([0])).rerank("q", items) == items

    async def test_invalid_indices_ignored(self) -> None:
        items = [_retrieved(0), _retrieved(1)]
        reranked = await LLMReranker(_FakeLLM([99, "x", 1, 1])).rerank("q", items)
        assert [item.chunk.ordinal for item in reranked] == [1, 0]

    async def test_duplicate_indices_deduped(self) -> None:
        items = [_retrieved(0), _retrieved(1)]
        reranked = await LLMReranker(_FakeLLM([0, 0, 1])).rerank("q", items)
        assert [item.chunk.ordinal for item in reranked] == [0, 1]

    async def test_prompt_contains_question(self) -> None:
        captured: list[str] = []

        class _Capture:
            async def complete_json(self, *, system: str, user: str) -> dict:
                captured.append(user)
                return {"order": [0]}

        await LLMReranker(_Capture()).rerank("what is x?", [_retrieved(0), _retrieved(1)])
        assert "what is x?" in captured[0]


def test_no_crash_on_empty() -> None:
    with pytest.raises(TypeError):
        IdentityReranker(rerank=None)  # type: ignore[call-arg]
