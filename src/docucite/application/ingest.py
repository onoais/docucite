"""Ingestion: parse -> clean -> chunk -> embed -> index, idempotent per (document, sha256)."""

import hashlib
import uuid
from dataclasses import dataclass

from docucite.adapters.parsing.registry import ParserRegistry
from docucite.chunking.structure_aware import chunk_blocks
from docucite.domain.entities import Chunk, Document, DocumentVersion
from docucite.ports.repositories import DocumentRepository, Embedder


@dataclass(frozen=True, slots=True)
class IngestResult:
    document_id: uuid.UUID
    version_id: uuid.UUID
    chunks: int
    skipped: bool


class IngestionService:
    def __init__(
        self,
        registry: ParserRegistry,
        embedder: Embedder,
        documents: DocumentRepository,
        repository: object,
        *,
        target_tokens: int = 400,
        overlap_tokens: int = 50,
    ) -> None:
        self._registry = registry
        self._embedder = embedder
        self._documents = documents
        self._repository = repository
        self._target_tokens = target_tokens
        self._overlap_tokens = overlap_tokens

    async def ingest(self, data: bytes, *, title: str, source_name: str, mime: str) -> IngestResult:
        digest = hashlib.sha256(data).hexdigest()
        existing = await self._find_existing(title, digest)
        if existing is not None:
            return IngestResult(
                document_id=existing.document_id, version_id=existing.id, chunks=0, skipped=True
            )

        parsed = self._registry.parse(data, title=title, source_name=source_name, mime=mime)
        drafts = chunk_blocks(
            parsed.blocks,
            target_tokens=self._target_tokens,
            overlap_tokens=self._overlap_tokens,
        )

        document_id = uuid.uuid4()
        version_id = uuid.uuid4()
        document = Document(id=document_id, title=title, source_name=source_name, mime=mime)
        version = DocumentVersion(id=version_id, document_id=document_id, sha256=digest, version=1)
        chunks = [
            Chunk(
                id=uuid.uuid4(),
                document_version_id=version_id,
                ordinal=draft.ordinal,
                parent_ordinal=draft.parent_ordinal,
                section_path=draft.section_path,
                page=draft.page,
                content=draft.content,
                token_count=draft.token_count,
                content_hash=draft.content_hash,
                parent_text=draft.parent_text,
            )
            for draft in drafts
        ]
        embeddings = await self._embedder.embed([chunk.content for chunk in chunks])
        await self._repository.save(document, version, chunks, embeddings)  # type: ignore[attr-defined]
        return IngestResult(
            document_id=document_id, version_id=version_id, chunks=len(chunks), skipped=False
        )

    async def _find_existing(self, title: str, digest: str) -> DocumentVersion | None:
        for document in await self._documents.list_all():
            if document.title != title:
                continue
            version = await self._documents.find_version_by_hash(str(document.id), digest)
            if version is not None:
                return version
        return None
