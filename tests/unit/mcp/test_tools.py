import uuid
from datetime import UTC, datetime

from docucite.application.answer import AnswerConfig, AnswerService
from docucite.application.retrieve import HybridRetriever, RetrievalConfig
from docucite.domain.entities import Chunk, Document, RetrievedChunk
from docucite.mcp_server.tools import DocuCiteTools

CHUNK_ID = uuid.uuid4()
DOC_ID = uuid.uuid4()


def _chunk() -> Chunk:
    return Chunk(
        id=CHUNK_ID,
        document_version_id=uuid.uuid4(),
        ordinal=0,
        parent_ordinal=0,
        section_path="Intro",
        page=3,
        content="The refund window is 30 days.",
        token_count=6,
        content_hash="h",
        parent_text="The refund window is 30 days.",
    )


class _FakeEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] for _ in texts]

    @property
    def dimensions(self) -> int:
        return 1


class _FakeRepo:
    async def vector_search(self, embedding, *, limit, filters=None):
        return [RetrievedChunk(_chunk(), 0.9, rank=1)]

    async def fulltext_search(self, query, *, limit, filters=None):
        return [RetrievedChunk(_chunk(), 0.8, rank=1)]

    async def get_many(self, chunk_ids):
        return []


class _FakeLLM:
    async def complete_json(self, *, system: str, user: str) -> dict:
        return {
            "answer": "30 days.",
            "claims": [
                {
                    "text": "30 days",
                    "chunk_ids": [str(CHUNK_ID)],
                    "quote": "The refund window is 30 days.",
                }
            ],
        }


class _FakeDocuments:
    def __init__(self, document: Document) -> None:
        self._document = document

    async def list_all(self):
        return [self._document]

    async def find_by_id(self, document_id: str):
        return (self._document, []) if document_id == str(self._document.id) else None

    async def find_version_by_hash(self, document_id, sha256):
        return None


class _Registered:
    def __init__(self) -> None:
        self.tools: list = []

    def tool(self, fn):
        self.tools.append(fn)
        return fn


def _tools() -> DocuCiteTools:
    document = Document(
        id=DOC_ID,
        title="Handbook",
        source_name="hb.pdf",
        mime="application/pdf",
        created_at=datetime.now(UTC),
    )
    return DocuCiteTools(
        HybridRetriever(_FakeRepo(), _FakeEmbedder(), RetrievalConfig(top_k=3)),
        AnswerService(_FakeLLM(), AnswerConfig(abstain_min_score=0.1)),
        _FakeDocuments(document),
    )


class TestDocuCiteTools:
    async def test_search_documents(self) -> None:
        results = await _tools().search_documents("refunds", top_k=3)
        assert results[0]["chunk_id"] == str(CHUNK_ID)
        assert results[0]["page"] == 3
        assert results[0]["rank"] == 1

    async def test_get_document_found(self) -> None:
        found = await _tools().get_document(str(DOC_ID))
        assert found is not None
        assert found["title"] == "Handbook"
        assert found["versions"] == []

    async def test_get_document_missing(self) -> None:
        assert await _tools().get_document(str(uuid.uuid4())) is None

    async def test_answer_with_citations(self) -> None:
        result = await _tools().answer_with_citations("How long are refunds?")
        assert result["answer"] == "30 days."
        assert result["abstained"] is False
        assert result["claims"][0]["verified"] is True
        assert result["citations"][0]["chunk_id"] == str(CHUNK_ID)


class TestRegisterTools:
    def test_registers_three_tools(self) -> None:
        from docucite.mcp_server.tools import register_tools

        mcp = _Registered()
        register_tools(mcp, _tools())
        assert [fn.__name__ for fn in mcp.tools] == [
            "search_documents",
            "get_document",
            "answer_with_citations",
        ]
