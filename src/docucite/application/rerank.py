"""Reranking stage: pluggable, defaults to a pass-through."""

from dataclasses import dataclass

from docucite.domain.entities import RetrievedChunk
from docucite.ports.repositories import LLMClient

RERANK_SYSTEM = """You reorder retrieved passages by how well each one answers the question.
Return JSON: {"order": [<indices, best first, at most 10>]}.
Only reorder, never invent indices."""


@dataclass(frozen=True, slots=True)
class IdentityReranker:
    async def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return chunks


class LLMReranker:
    """Listwise rerank via the chat model; keeps unmentioned chunks at the tail."""

    def __init__(self, llm: LLMClient, *, keep: int = 10) -> None:
        self._llm = llm
        self._keep = keep

    async def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if len(chunks) < 2:
            return chunks
        listing = "\n".join(
            f"[{index}] {item.chunk.content[:400]}"
            for index, item in enumerate(chunks[: self._keep])
        )
        response = await self._llm.complete_json(
            system=RERANK_SYSTEM, user=f"Question: {query}\n\nPassages:\n{listing}"
        )
        order = response.get("order", [])
        seen: set[int] = set()
        reranked: list[RetrievedChunk] = []
        for raw_index in order:
            if (
                isinstance(raw_index, int)
                and 0 <= raw_index < len(chunks)
                and raw_index not in seen
            ):
                seen.add(raw_index)
                reranked.append(chunks[raw_index])
        reranked.extend(item for index, item in enumerate(chunks) if index not in seen)
        return [
            RetrievedChunk(chunk=item.chunk, score=item.score, rank=position)
            for position, item in enumerate(reranked, start=1)
        ]
