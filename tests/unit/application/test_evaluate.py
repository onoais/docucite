import json
import uuid

import pytest

from docucite.application.answer import AnswerConfig, AnswerService
from docucite.application.evaluate import (
    DEFAULT_CONFIGS,
    EvalConfig,
    Evaluator,
    GoldenQuestion,
    load_golden_set,
)
from docucite.application.retrieve import HybridRetriever, RetrievalConfig
from docucite.domain.entities import Chunk, RetrievedChunk

CHUNK_ID = uuid.uuid4()


def _chunk() -> Chunk:
    return Chunk(
        id=CHUNK_ID,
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
        return [[0.1] for _ in texts]

    @property
    def dimensions(self) -> int:
        return 1


class _FakeRepo:
    def __init__(self, hits: bool = True) -> None:
        self._hits = hits

    async def vector_search(self, embedding, *, limit, filters=None):
        return [RetrievedChunk(_chunk(), 0.9)] if self._hits else []

    async def fulltext_search(self, query, *, limit, filters=None):
        return [RetrievedChunk(_chunk(), 0.8)] if self._hits else []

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


class _FakeReranker:
    async def rerank(self, query, chunks):
        return chunks


def _evaluator(hits: bool = True) -> Evaluator:
    return Evaluator(
        retriever=HybridRetriever(_FakeRepo(hits), _FakeEmbedder(), RetrievalConfig(top_k=5)),
        answerer=AnswerService(_FakeLLM(), AnswerConfig(abstain_min_score=0.1)),
        reranker=_FakeReranker(),
    )


def test_load_golden_set(tmp_path) -> None:
    path = tmp_path / "golden.json"
    path.write_text(
        json.dumps(
            [
                {"question": "q1", "expected_sources": [str(CHUNK_ID)], "reference_answer": "a"},
                {"question": "q2", "answerable": False},
            ]
        ),
        encoding="utf-8",
    )
    dataset = load_golden_set(path)
    assert dataset[0].expected_sources == (str(CHUNK_ID),)
    assert dataset[1].answerable is False


class TestEvaluator:
    async def test_hit_metrics(self) -> None:
        item = GoldenQuestion("How long?", (str(CHUNK_ID),), "30 days")
        row = await _evaluator().evaluate_question(item, DEFAULT_CONFIGS[0])
        assert row["recall@1"] == 1.0
        assert row["mrr"] == 1.0
        assert row["ndcg@5"] == pytest.approx(1.0)
        assert row["citation_validity"] == 1.0
        assert row["abstention_accuracy"] == 1.0
        assert row["latency_ms"] >= 0

    async def test_miss_metrics(self) -> None:
        item = GoldenQuestion("q", (str(uuid.uuid4()),), "a")
        row = await _evaluator().evaluate_question(item, DEFAULT_CONFIGS[0])
        assert row["recall@5"] == 0.0
        assert row["mrr"] == 0.0

    async def test_unanswerable_prefers_abstention(self) -> None:
        item = GoldenQuestion("off-topic", (), "", answerable=False)
        row = await _evaluator(hits=False).evaluate_question(item, DEFAULT_CONFIGS[0])
        assert row["abstention_accuracy"] == 1.0
        assert row["citation_validity"] == 1.0

    async def test_rerank_config_path(self) -> None:
        item = GoldenQuestion("q", (str(CHUNK_ID),), "a")
        row = await _evaluator().evaluate_question(item, EvalConfig("hr", True, True))
        assert row["recall@1"] == 1.0

    async def test_run_all_configs(self, tmp_path) -> None:
        path = tmp_path / "golden.json"
        path.write_text(
            json.dumps([{"question": "q", "expected_sources": [str(CHUNK_ID)]}]),
            encoding="utf-8",
        )
        run_id, results = await _evaluator().run(dataset_path=str(path))
        assert isinstance(run_id, uuid.UUID)
        assert set(results) == {"baseline", "hybrid", "hybrid_rerank"}
        assert "recall@5" in results["hybrid"]

    async def test_run_selected_configs(self, tmp_path) -> None:
        path = tmp_path / "golden.json"
        path.write_text(json.dumps([{"question": "q"}]), encoding="utf-8")
        _, results = await _evaluator().run(dataset_path=str(path), configs=["hybrid"])
        assert set(results) == {"hybrid"}
