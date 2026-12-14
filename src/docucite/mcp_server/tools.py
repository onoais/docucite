from dataclasses import asdict
from typing import Any

from docucite.application.answer import AnswerService
from docucite.application.retrieve import HybridRetriever
from docucite.ports.repositories import DocumentRepository


class DocuCiteTools:
    """Framework-agnostic tool implementations; the MCP layer only registers them."""

    def __init__(
        self,
        retriever: HybridRetriever,
        answerer: AnswerService,
        documents: DocumentRepository,
    ) -> None:
        self._retriever = retriever
        self._answerer = answerer
        self._documents = documents

    async def search_documents(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        result = await self._retriever.retrieve(query, top_k=top_k)
        return [
            {
                "chunk_id": str(item.chunk.id),
                "score": round(item.score, 6),
                "rank": item.rank,
                "page": item.chunk.page,
                "section_path": item.chunk.section_path,
                "content": item.chunk.content,
            }
            for item in result.chunks
        ]

    async def get_document(self, document_id: str) -> dict[str, Any] | None:
        found = await self._documents.find_by_id(document_id)
        if found is None:
            return None
        document, versions = found
        return {
            "id": str(document.id),
            "title": document.title,
            "source_name": document.source_name,
            "mime": document.mime,
            "versions": [version.version for version in versions],
        }

    async def answer_with_citations(self, question: str) -> dict[str, Any]:
        result = await self._retriever.retrieve(question)
        answer = await self._answerer.answer(question, result.chunks)
        return {
            "answer": answer.text,
            "abstained": answer.abstained,
            "claims": [
                {
                    "text": claim.text,
                    "chunk_ids": [str(cid) for cid in claim.chunk_ids],
                    "verified": claim.verified,
                }
                for claim in answer.claims
            ],
            "citations": [
                {**asdict(citation), "chunk_id": str(citation.chunk_id)}
                for citation in answer.citations
            ],
        }


def register_tools(mcp: Any, tools: DocuCiteTools) -> None:
    @mcp.tool
    async def search_documents(query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search indexed documents and return the best chunks with their sources."""
        return await tools.search_documents(query, top_k)

    @mcp.tool
    async def get_document(document_id: str) -> dict[str, Any] | None:
        """Fetch metadata for one ingested document."""
        return await tools.get_document(document_id)

    @mcp.tool
    async def answer_with_citations(question: str) -> dict[str, Any]:
        """Answer a question from the corpus with verified citations, or abstain."""
        return await tools.answer_with_citations(question)
