import uuid
from dataclasses import dataclass

import httpx
import pytest

from docucite.api.main import create_app
from docucite.application.answer import AnswerConfig, AnswerService
from docucite.application.retrieve import HybridRetriever, RetrievalConfig
from docucite.domain.entities import Chunk, RetrievedChunk
from docucite.domain.errors import NotFound

chunk_id = uuid.uuid4()


def _chunk() -> Chunk:
    return Chunk(
        id=chunk_id,
        document_version_id=uuid.uuid4(),
        ordinal=0,
        parent_ordinal=0,
        section_path="Intro",
        page=1,
        content="The refund window is 30 days.",
        token_count=6,
        content_hash="h",
        parent_text="The refund window is 30 days.",
    )


class _FakeEmbedder:
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    @property
    def dimensions(self) -> int:
        return 2


class _FakeChunkRepo:
    def __init__(self, chunk: Chunk) -> None:
        self._chunk = chunk

    async def vector_search(self, embedding, *, limit, filters=None):
        return [RetrievedChunk(self._chunk, 0.9, rank=1)]

    async def fulltext_search(self, query, *, limit, filters=None):
        return [RetrievedChunk(self._chunk, 0.5, rank=1)]

    async def get_many(self, chunk_ids):
        return [self._chunk]


class _FakeLLM:
    async def complete_json(self, *, system: str, user: str) -> dict:
        return {
            "answer": "Refunds last 30 days.",
            "claims": [
                {
                    "text": "30 days",
                    "chunk_ids": [str(chunk_id)],
                    "quote": "The refund window is 30 days.",
                }
            ],
        }


class _FakeReranker:
    def __init__(self) -> None:
        self.called = False

    async def rerank(self, query, chunks):
        self.called = True
        return list(reversed(chunks))


class _FakeDocuments:
    def __init__(self, document) -> None:
        self._document = document

    async def list_all(self):
        return [self._document]

    async def find_by_id(self, document_id: str):
        if document_id == str(self._document.id):
            return self._document, []
        return None


class _FakeIngestion:
    async def ingest(self, data, *, title, source_name, mime):
        from docucite.application.ingest import IngestResult

        return IngestResult(
            document_id=uuid.uuid4(), version_id=uuid.uuid4(), chunks=2, skipped=False
        )


class _FakeEvaluator:
    async def run(self, *, dataset_path: str, configs: list[str]):
        return uuid.uuid4(), {"baseline": {"recall@5": 0.5}, "hybrid": {"recall@5": 0.7}}


class _FakeConnection:
    async def __aenter__(self) -> "_FakeConnection":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def fetchval(self, query: str) -> int:
        return 1


class _FakePool:
    def acquire(self) -> _FakeConnection:
        return _FakeConnection()


class _FakeRedis:
    async def ping(self) -> None:
        return None


@dataclass
class _Deps:
    documents: _FakeDocuments
    ingestion: _FakeIngestion
    retriever: HybridRetriever
    answerer: AnswerService
    reranker: _FakeReranker
    evaluator: _FakeEvaluator
    pool: _FakePool
    redis: _FakeRedis


def _client(deps: _Deps) -> httpx.AsyncClient:
    app = create_app()
    app.state.dependencies = deps
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _deps() -> _Deps:
    from docucite.domain.entities import Document

    chunk = _chunk()
    document = Document(
        id=uuid.uuid4(), title="Handbook", source_name="hb.pdf", mime="application/pdf"
    )
    return _Deps(
        documents=_FakeDocuments(document),
        ingestion=_FakeIngestion(),
        retriever=HybridRetriever(_FakeChunkRepo(chunk), _FakeEmbedder(), RetrievalConfig(top_k=3)),
        answerer=AnswerService(_FakeLLM(), AnswerConfig(abstain_min_score=0.1)),
        reranker=_FakeReranker(),
        evaluator=_FakeEvaluator(),
        pool=_FakePool(),
        redis=_FakeRedis(),
    )


class TestApi:
    async def test_health(self) -> None:
        async with _client(_deps()) as client:
            response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["data"]["status"] == "ok"

    async def test_ready_ok(self) -> None:
        async with _client(_deps()) as client:
            response = await client.get("/ready")
        assert response.status_code == 200
        assert response.json()["data"]["postgres"] is True

    async def test_ready_without_dependencies_is_degraded(self) -> None:
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/ready")
        assert response.status_code == 503

    async def test_query_returns_citations(self) -> None:
        async with _client(_deps()) as client:
            response = await client.post(
                "/v1/query", json={"question": "How long are refunds?", "top_k": 3}
            )
        body = response.json()
        assert response.status_code == 200
        assert body["data"]["answer"] == "Refunds last 30 days."
        assert body["data"]["abstained"] is False
        assert body["data"]["claims_verified"] == body["data"]["claims_total"]
        assert len(body["data"]["citations"]) == 1

    async def test_query_with_rerank_calls_reranker(self) -> None:
        deps = _deps()
        async with _client(deps) as client:
            await client.post("/v1/query", json={"question": "q", "rerank": True})
        assert deps.reranker.called

    async def test_query_validation_error(self) -> None:
        async with _client(_deps()) as client:
            response = await client.post("/v1/query", json={"question": ""})
        assert response.status_code == 422

    async def test_query_abstains_without_hits(self) -> None:
        deps = _deps()

        class _EmptyRepo(_FakeChunkRepo):
            async def vector_search(self, embedding, *, limit, filters=None):
                return []

            async def fulltext_search(self, query, *, limit, filters=None):
                return []

        deps.retriever = HybridRetriever(_EmptyRepo(_chunk()), _FakeEmbedder())
        async with _client(deps) as client:
            response = await client.post("/v1/query", json={"question": "q"})
        assert response.json()["data"]["abstained"] is True

    async def test_ingest_multipart(self) -> None:
        async with _client(_deps()) as client:
            response = await client.post(
                "/v1/documents",
                files={"file": ("t.pdf", b"pdf-bytes", "application/pdf")},
                data={"title": "T"},
            )
        assert response.status_code == 200
        assert response.json()["data"]["chunks"] == 2

    async def test_list_documents(self) -> None:
        async with _client(_deps()) as client:
            response = await client.get("/v1/documents")
        assert response.json()["data"][0]["title"] == "Handbook"

    async def test_get_document(self) -> None:
        deps = _deps()
        doc_id = deps.documents._document.id
        async with _client(deps) as client:
            response = await client.get(f"/v1/documents/{doc_id}")
        assert response.json()["data"]["id"] == str(doc_id)

    async def test_get_document_not_found(self) -> None:
        async with _client(_deps()) as client:
            response = await client.get(f"/v1/documents/{uuid.uuid4()}")
        assert response.status_code == 404
        assert response.json()["success"] is False
        assert response.json()["data"]["code"] == "NotFound"

    async def test_eval_run(self) -> None:
        async with _client(_deps()) as client:
            response = await client.post("/v1/eval/runs", json={"dataset_path": "x.json"})
        assert response.status_code == 200
        assert "baseline" in response.json()["data"]["results"]

    async def test_value_error_handler(self) -> None:
        deps = _deps()

        class _BrokenRetriever:
            async def retrieve(self, *args, **kwargs):
                raise ValueError("bad input")

        deps.retriever = _BrokenRetriever()  # type: ignore[assignment]
        async with _client(deps) as client:
            response = await client.post("/v1/query", json={"question": "q"})
        assert response.status_code == 422
        assert response.json()["data"]["code"] == "ValueError"

    def test_not_found_is_domain_error(self) -> None:
        with pytest.raises(NotFound):
            raise NotFound("x")
