import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from docucite.adapters.persistence.postgres_repository import (
    PostgresRepository,
    _build_filters,
    _vector_literal,
)
from docucite.domain.entities import Chunk, Document, DocumentVersion
from docucite.domain.errors import StorageError


class FakeConnection:
    def __init__(
        self,
        fetch_rows: list[dict[str, Any]] | None = None,
        fetchrow_row: dict[str, Any] | None = None,
    ) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._fetch_rows = fetch_rows or []
        self._fetchrow_row = fetchrow_row

    async def execute(self, sql: str, *args: Any) -> None:
        self.calls.append((sql, args))

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, args))
        return self._fetch_rows

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self.calls.append((sql, args))
        return self._fetchrow_row

    @asynccontextmanager
    async def transaction(self):
        yield self


class FakePool:
    def __init__(self, connection: FakeConnection) -> None:
        self._connection = connection

    def acquire(self) -> Any:
        @asynccontextmanager
        async def _acquire():
            yield self._connection

        return _acquire()


def _chunk(version_id: uuid.UUID, ordinal: int = 0) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        document_version_id=version_id,
        ordinal=ordinal,
        parent_ordinal=0,
        section_path="",
        page=1,
        content="text",
        token_count=1,
        content_hash="h",
    )


class TestHelpers:
    def test_vector_literal(self) -> None:
        assert _vector_literal([1.0, 0.5]) == "[1.00000000,0.50000000]"

    def test_build_filters_empty(self) -> None:
        assert _build_filters(None, start_index=3) == ("", [])
        assert _build_filters({}, start_index=3) == ("", [])

    def test_build_filters_parameterized(self) -> None:
        sql, params = _build_filters({"title": "A"}, start_index=3)
        assert sql == " AND d.title = $3"
        assert params == ["A"]

    def test_build_filters_multiple(self) -> None:
        sql, params = _build_filters({"title": "A", "mime": "M"}, start_index=3)
        assert sql == " AND d.title = $3 AND d.mime = $4"
        assert params == ["A", "M"]


class TestSave:
    async def test_save_writes_document_version_and_chunks(self) -> None:
        connection = FakeConnection()
        repo = PostgresRepository(FakePool(connection))
        doc = Document(id=uuid.uuid4(), title="T", source_name="t.pdf", mime="application/pdf")
        version = DocumentVersion(id=uuid.uuid4(), document_id=doc.id, sha256="abc", version=1)
        chunks = [_chunk(version.id, 0), _chunk(version.id, 1)]

        await repo.save(doc, version, chunks, [[0.1], [0.2]])

        assert len(connection.calls) == 4  # document + version + 2 chunks
        chunk_call = connection.calls[2]
        assert "[0.10000000]" in chunk_call[1]

    async def test_save_length_mismatch(self) -> None:
        repo = PostgresRepository(FakePool(FakeConnection()))
        doc = Document(id=uuid.uuid4(), title="T", source_name="t.pdf", mime="application/pdf")
        version = DocumentVersion(id=uuid.uuid4(), document_id=doc.id, sha256="abc", version=1)
        with pytest.raises(StorageError):
            await repo.save(doc, version, [_chunk(version.id)], [])


class TestReads:
    async def test_find_version_by_hash_found(self) -> None:
        doc_id, version_id = uuid.uuid4(), uuid.uuid4()
        row = {"id": version_id, "document_id": doc_id, "sha256": "abc", "version": 2}
        repo = PostgresRepository(FakePool(FakeConnection(fetchrow_row=row)))
        found = await repo.find_version_by_hash(str(doc_id), "abc")
        assert found is not None
        assert found.version == 2

    async def test_find_version_by_hash_missing(self) -> None:
        repo = PostgresRepository(FakePool(FakeConnection()))
        assert await repo.find_version_by_hash(str(uuid.uuid4()), "nope") is None

    async def test_find_by_id_missing(self) -> None:
        repo = PostgresRepository(FakePool(FakeConnection()))
        assert await repo.find_by_id(str(uuid.uuid4())) is None

    async def test_find_by_id_found(self) -> None:
        doc_id = uuid.uuid4()
        row = {
            "id": doc_id,
            "title": "T",
            "source_name": "t.pdf",
            "mime": "application/pdf",
            "created_at": datetime.now(UTC),
        }
        version_row = {"id": uuid.uuid4(), "document_id": doc_id, "sha256": "s", "version": 1}
        repo = PostgresRepository(
            FakePool(FakeConnection(fetch_rows=[version_row], fetchrow_row=row))
        )
        result = await repo.find_by_id(str(doc_id))
        assert result is not None
        assert result[0].title == "T"
        assert [v.version for v in result[1]] == [1]

    async def test_list_all(self) -> None:
        row = {
            "id": uuid.uuid4(),
            "title": "T",
            "source_name": "t.pdf",
            "mime": "application/pdf",
            "created_at": datetime.now(UTC),
        }
        repo = PostgresRepository(FakePool(FakeConnection(fetch_rows=[row])))
        assert len(await repo.list_all()) == 1

    async def test_get_many(self) -> None:
        cid = uuid.uuid4()
        row = {
            "id": cid,
            "document_version_id": uuid.uuid4(),
            "ordinal": 0,
            "parent_ordinal": 0,
            "section_path": "",
            "page": None,
            "content": "c",
            "token_count": 1,
            "content_hash": "h",
        }
        repo = PostgresRepository(FakePool(FakeConnection(fetch_rows=[row])))
        chunks = await repo.get_many([str(cid)])
        assert chunks[0].id == cid


class TestSearch:
    async def test_vector_search_passes_limit_and_filters(self) -> None:
        connection = FakeConnection()
        repo = PostgresRepository(FakePool(connection))
        await repo.vector_search([0.1, 0.2], limit=5, filters={"title": "A"})
        sql, args = connection.calls[0]
        assert "<=>" in sql
        assert args[1] == 5
        assert args[2] == "A"

    async def test_vector_search_maps_rows(self) -> None:
        row = {
            "id": uuid.uuid4(),
            "document_version_id": uuid.uuid4(),
            "ordinal": 0,
            "parent_ordinal": 0,
            "section_path": "s",
            "page": 2,
            "content": "c",
            "token_count": 1,
            "content_hash": "h",
            "score": 0.75,
            "title": "Doc",
        }
        repo = PostgresRepository(FakePool(FakeConnection(fetch_rows=[row])))
        results = await repo.vector_search([0.1], limit=1)
        assert results[0].score == 0.75
        assert results[0].chunk.page == 2

    async def test_fulltext_search(self) -> None:
        connection = FakeConnection()
        repo = PostgresRepository(FakePool(connection))
        await repo.fulltext_search("hello", limit=3)
        sql, args = connection.calls[0]
        assert "plainto_tsquery" in sql
        assert args == ("hello", 3)
