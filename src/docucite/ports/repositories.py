from typing import Protocol

from docucite.domain.entities import (
    Answer,
    Chunk,
    Citation,
    Claim,
    Document,
    DocumentVersion,
    ParsedDocument,
    RetrievedChunk,
)

__all__ = [
    "Answer",
    "ChunkRepository",
    "Chunk",
    "Citation",
    "Claim",
    "DocumentParser",
    "DocumentRepository",
    "Document",
    "DocumentVersion",
    "Embedder",
    "IngestionStore",
    "LLMClient",
    "ParsedDocument",
    "RetrievedChunk",
]


class DocumentParser(Protocol):
    def supports(self, mime: str) -> bool: ...

    def parse(self, data: bytes, *, title: str, source_name: str, mime: str) -> ParsedDocument: ...


class Embedder(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class LLMClient(Protocol):
    async def complete_json(self, *, system: str, user: str) -> dict: ...


class DocumentRepository(Protocol):
    async def find_by_id(
        self, document_id: str
    ) -> tuple[Document, list[DocumentVersion]] | None: ...

    async def list_all(self) -> list[Document]: ...

    async def find_version_by_hash(
        self, document_id: str, sha256: str
    ) -> DocumentVersion | None: ...


class IngestionStore(Protocol):
    async def save(
        self,
        document: Document,
        version: DocumentVersion,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None: ...


class ChunkRepository(Protocol):
    async def vector_search(
        self, embedding: list[float], *, limit: int, filters: dict | None = None
    ) -> list[RetrievedChunk]: ...

    async def fulltext_search(
        self, query: str, *, limit: int, filters: dict | None = None
    ) -> list[RetrievedChunk]: ...

    async def get_many(self, chunk_ids: list[str]) -> list[Chunk]: ...
