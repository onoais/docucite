import hashlib
import uuid

import pytest

from docucite.adapters.parsing.registry import ParserRegistry
from docucite.adapters.parsing.text_parser import TextParser
from docucite.application.ingest import IngestionService
from docucite.domain.entities import DocumentVersion
from docucite.domain.errors import ParseError


class _FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[0.1, 0.2] for _ in texts]

    @property
    def dimensions(self) -> int:
        return 2


class _FakeDocuments:
    def __init__(self, existing: DocumentVersion | None = None) -> None:
        from docucite.domain.entities import Document

        self._existing = existing
        self._document = Document(
            id=uuid.uuid4(), title="note", source_name="note.md", mime="text/markdown"
        )

    async def list_all(self):
        return [self._document]

    async def find_version_by_hash(self, document_id: str, sha256: str):
        return self._existing

    async def find_by_id(self, document_id: str):
        return None

    async def save(self, document, version, chunks):
        return None


class _FakeRepository:
    def __init__(self) -> None:
        self.saved: tuple | None = None

    async def save(self, document, version, chunks, embeddings) -> None:
        self.saved = (document, version, chunks, embeddings)


def _service(repository: _FakeRepository, documents: _FakeDocuments, embedder=None):
    return IngestionService(
        ParserRegistry([TextParser()]),
        embedder or _FakeEmbedder(),
        documents,
        repository,
        target_tokens=30,
        overlap_tokens=5,
    )


class TestTextParser:
    def test_supports(self) -> None:
        assert TextParser().supports("text/markdown")
        assert TextParser().supports("text/plain")
        assert not TextParser().supports("application/pdf")

    def test_parse_tracks_headings(self) -> None:
        data = b"# Policy\n\nRefunds are open.\n\n## Limits\n\nAfter 30 days."
        parsed = TextParser().parse(data, title="T", source_name="t.md", mime="text/markdown")
        assert parsed.blocks[0].section_path == "Policy"
        assert parsed.blocks[1].section_path == "Policy"
        assert parsed.blocks[3].section_path == "Limits"

    def test_invalid_utf8(self) -> None:
        with pytest.raises(ParseError):
            TextParser().parse(b"\xff\xfe", title="T", source_name="t.txt", mime="text/plain")

    def test_empty(self) -> None:
        with pytest.raises(ParseError):
            TextParser().parse(b"  \n\n ", title="T", source_name="t.txt", mime="text/plain")


class TestIngestionService:
    async def test_ingests_and_saves_chunks(self) -> None:
        repository = _FakeRepository()
        embedder = _FakeEmbedder()
        service = _service(repository, _FakeDocuments(), embedder)
        result = await service.ingest(
            b"# A\n\n" + b" ".join(b"word%d." % i for i in range(100)),
            title="note",
            source_name="note.md",
            mime="text/markdown",
        )
        assert result.skipped is False
        assert result.chunks > 1
        assert repository.saved is not None
        _doc, _version, chunks, embeddings = repository.saved
        assert len(chunks) == len(embeddings) == result.chunks
        assert len(embedder.calls) == 1

    async def test_idempotent_by_sha256(self) -> None:
        data = b"# A\n\nshort text"
        digest = hashlib.sha256(data).hexdigest()
        document_id = uuid.uuid4()
        existing = DocumentVersion(
            id=uuid.uuid4(), document_id=document_id, sha256=digest, version=1
        )
        repository = _FakeRepository()
        service = _service(repository, _FakeDocuments(existing))
        result = await service.ingest(
            data, title="note", source_name="note.md", mime="text/markdown"
        )
        assert result.skipped is True
        assert result.version_id == existing.id
        assert repository.saved is None

    async def test_unsupported_mime_raises(self) -> None:
        service = _service(_FakeRepository(), _FakeDocuments())
        with pytest.raises(Exception, match="image/png"):
            await service.ingest(b"x", title="t", source_name="t.png", mime="image/png")
