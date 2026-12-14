import uuid

import pytest

from docucite.application.metrics import (
    aggregate,
    compare_configs,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from docucite.domain.entities import Chunk, RetrievedChunk


def _ranked(cid: int) -> RetrievedChunk:
    chunk = Chunk(
        id=uuid.UUID(int=cid),
        document_version_id=uuid.uuid4(),
        ordinal=0,
        parent_ordinal=0,
        section_path="",
        page=1,
        content="c",
        token_count=1,
        content_hash="h",
    )
    return RetrievedChunk(chunk=chunk, score=0.0, rank=cid)


@pytest.fixture()
def ranked() -> list[RetrievedChunk]:
    return [_ranked(1), _ranked(2), _ranked(3)]


def test_recall_hit_and_miss(ranked) -> None:
    expected = {str(uuid.UUID(int=2))}
    assert recall_at_k(ranked, expected, k=3) == 1.0
    assert recall_at_k(ranked, expected, k=1) == 0.0
    assert recall_at_k(ranked, set(), k=1) == 1.0


def test_mrr(ranked) -> None:
    assert reciprocal_rank(ranked, {str(uuid.UUID(int=2))}) == pytest.approx(0.5)
    assert reciprocal_rank(ranked, {str(uuid.UUID(int=99))}) == 0.0


def test_ndcg(ranked) -> None:
    assert ndcg_at_k(ranked, {str(uuid.UUID(int=1))}, k=5) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, {str(uuid.UUID(int=3))}, k=5) < 1.0
    assert ndcg_at_k(ranked, set(), k=5) == 1.0


def test_percentile() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.5) == pytest.approx(25.0)
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 1.0) == 40.0
    assert percentile([], 0.5) == 0.0


def test_aggregate_empty() -> None:
    assert aggregate([]) == {}


def test_aggregate_and_compare() -> None:
    row = {
        "recall@1": 1.0,
        "recall@3": 1.0,
        "recall@5": 1.0,
        "mrr": 0.5,
        "ndcg@5": 0.7,
        "citation_validity": 1.0,
        "abstention_accuracy": 1.0,
        "latency_ms": 12.0,
    }
    metrics = aggregate([row, row])
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["latency_p95_ms"] == pytest.approx(12.0)
    table = compare_configs({"baseline": metrics, "hybrid": metrics})
    assert "| Metric | baseline | hybrid |" in table
    assert "| mrr | 0.500 | 0.500 |" in table
    assert compare_configs({}) == ""
