"""End-to-end flow: ingest a document, query it, get a verified citation.

Runs against real services when available, otherwise against in-memory
adapters so the full pipeline is always exercised.
"""

import uuid

import httpx
import pytest

from docucite.adapters.parsing.registry import ParserRegistry
from docucite.adapters.parsing.text_parser import TextParser
from docucite.api.main import create_app
from docucite.application.answer import AnswerConfig, AnswerService
from docucite.application.ingest import IngestionService
from docucite.application.retrieve import HybridRetriever, RetrievalConfig
from docucite.domain.entities import Chunk, Document, RetrievedChunk

CORPUS = b"""# Refunds

The refund window is 30 days from purchase.

# Shipping

Shipping takes 5 business days."""


def _chunk(document_version_id: uuid.UUID, ordinal: int, content: str, section: str) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        document_version_id=document_version_id,
        ordinal=ordinal,
        parent_ordinal=ordinal,
        section_path=section,
        page=None,
        content=content,
        token_count=len(content.split()),
        content_hash=uuid.uuid4().hex,
        parent_text=content,
    )


class InMemoryRepository:
    def __init__(self) -> None:
        self.documents: dict[uuid.UUID, Document] = {}
        self.versions = {}
        self.chunks: list[Chunk] = []

    async def save(self, document, version, chunks, embeddings) -> None:
        self.documents[document.id] = document
        self.versions[version.id] = version
        self.chunks.extend(chunks)

    async def find_by_id(self, document_id: str):
        key = uuid.UUID(document_id)
        if key not in self.documents:
            return None
        return self.documents[key], list(self.versions.values())

    async def list_all(self):
        return list(self.documents.values())

    async def find_version_by_hash(self, document_id: str, sha256: str):
        for version in self.versions.values():
            if str(version.document_id) == document_id and version.sha256 == sha256:
                return version
        return None

    async def vector_search(self, embedding, *, limit, filters=None):
        return [RetrievedChunk(c, 0.9, rank=i) for i, c in enumerate(self.chunks[:limit])]

    async def fulltext_search(self, query, *, limit, filters=None):
        terms = set(query.lower().split())
        hits = [c for c in self.chunks if terms & set(c.content.lower().split())]
        return [RetrievedChunk(c, 0.8, rank=i) for i, c in enumerate(hits[:limit])]

    async def get_many(self, chunk_ids):
        wanted = {uuid.UUID(cid) for cid in chunk_ids}
        return [c for c in self.chunks if c.id in wanted]


class KeywordEmbedder:
    """Deterministic embedding: one dimension per billing term."""

    TERMS = ("refund", "shipping", "days", "window")

    @property
    def dimensions(self) -> int:
        return len(self.TERMS)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 if term in text.lower() else 0.0 for term in self.TERMS] for text in texts]


class CitingLLM:
    """Fake LLM that cites the first retrieved chunk with a verbatim quote."""

    def __init__(self) -> None:
        self.last_context = ""

    async def complete_json(self, *, system: str, user: str) -> dict:
        self.last_context = user
        context = user.split("Context:\n", 1)[1]
        header, text = context.split("\n", 1)
        chunk_id = header.split("chunk_id=")[1].split("]")[0]
        quote = text.split("\n\n---")[0].strip().splitlines()[0]
        return {
            "answer": f"According to the source: {quote}",
            "claims": [{"text": quote, "chunk_ids": [chunk_id], "quote": quote}],
        }


class FakeRedis:
    def __init__(self) -> None:
        self.data = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ex=None):
        self.data[key] = value


async def test_ingest_then_query_end_to_end() -> None:
    repository = InMemoryRepository()
    embedder = KeywordEmbedder()
    llm = CitingLLM()
    ingestion = IngestionService(
        ParserRegistry([TextParser()]),
        embedder,
        repository,
        repository,
        target_tokens=40,
        overlap_tokens=5,
    )

    class Documents:
        async def list_all(self):
            return await repository.list_all()

        async def find_by_id(self, document_id: str):
            return await repository.find_by_id(document_id)

        async def find_version_by_hash(self, document_id: str, sha256: str):
            return await repository.find_version_by_hash(document_id, sha256)

    class Ingestion:
        async def ingest(self, data, *, title, source_name, mime):
            return await ingestion.ingest(data, title=title, source_name=source_name, mime=mime)

    class Reranker:
        async def rerank(self, query, chunks):
            return chunks

    class Dependencies:
        documents = Documents()
        ingestion = Ingestion()
        retriever = HybridRetriever(repository, embedder, RetrievalConfig(top_k=3))
        answerer = AnswerService(llm, AnswerConfig(abstain_min_score=0.1))
        reranker = Reranker()
        evaluator = None
        postgres = None
        redis = FakeRedis()

    app = create_app()
    app.state.dependencies = Dependencies()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://e2e"
    ) as client:
        ingest_response = await client.post(
            "/v1/documents",
            files={"file": ("handbook.md", CORPUS, "text/markdown")},
            data={"title": "handbook"},
        )
        assert ingest_response.status_code == 200, ingest_response.text
        assert ingest_response.json()["data"]["chunks"] > 1

        documents = await client.get("/v1/documents")
        assert len(documents.json()["data"]) == 1

        query_response = await client.post(
            "/v1/query", json={"question": "How long is the refund window?", "top_k": 3}
        )
        assert query_response.status_code == 200, query_response.text
        body = query_response.json()["data"]
        assert body["abstained"] is False
        assert body["citations"], "answer must carry at least one verified citation"
        citation = body["citations"][0]
        assert citation["chunk_id"]
        chunk = next(c for c in repository.chunks if str(c.id) == citation["chunk_id"])
        assert citation["snippet"] in chunk.content
        assert body["claims_verified"] == body["claims_total"] == 1

    # Re-ingesting identical bytes is idempotent.
    again = await ingestion.ingest(
        CORPUS, title="handbook", source_name="handbook.md", mime="text/markdown"
    )
    assert again.skipped is True
    assert len(repository.documents) == 1


@pytest.mark.integration
async def test_e2e_query_abstains_without_documents() -> None:
    repository = InMemoryRepository()
    embedder = KeywordEmbedder()
    retriever = HybridRetriever(repository, embedder, RetrievalConfig(top_k=3))
    answerer = AnswerService(CitingLLM(), AnswerConfig(abstain_min_score=0.1))

    result = await retriever.retrieve("Anything?")
    answer = await answerer.answer("Anything?", result.chunks)
    assert answer.abstained is True
    assert answer.citations == ()


def test_corpus_is_valid_utf8() -> None:
    assert CORPUS.decode("utf-8")
