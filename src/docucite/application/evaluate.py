"""Evaluation harness: runs a golden QA set across retrieval/answer configurations."""

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from docucite.application.answer import AnswerService
from docucite.application.metrics import (
    aggregate,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from docucite.application.retrieve import HybridRetriever


@dataclass(frozen=True, slots=True)
class GoldenQuestion:
    question: str
    expected_sources: tuple[str, ...]
    reference_answer: str
    answerable: bool = True


@dataclass(frozen=True, slots=True)
class EvalConfig:
    name: str
    use_hybrid: bool
    rerank: bool


DEFAULT_CONFIGS: tuple[EvalConfig, ...] = (
    EvalConfig("baseline", use_hybrid=False, rerank=False),
    EvalConfig("hybrid", use_hybrid=True, rerank=False),
    EvalConfig("hybrid_rerank", use_hybrid=True, rerank=True),
)


def load_golden_set(path: str | Path) -> list[GoldenQuestion]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        GoldenQuestion(
            question=item["question"],
            expected_sources=tuple(item.get("expected_sources", [])),
            reference_answer=item.get("reference_answer", ""),
            answerable=item.get("answerable", True),
        )
        for item in raw
    ]


class Evaluator:
    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        answerer: AnswerService,
        reranker=None,
        top_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._answerer = answerer
        self._reranker = reranker
        self._top_k = top_k

    async def evaluate_question(self, item: GoldenQuestion, config: EvalConfig) -> dict[str, float]:
        started = time.perf_counter()
        retrieval = await self._retriever.retrieve(
            item.question, top_k=self._top_k, use_hybrid=config.use_hybrid
        )
        chunks = retrieval.chunks
        if config.rerank and self._reranker is not None:
            chunks = await self._reranker.rerank(item.question, chunks)
        answer = await self._answerer.answer(item.question, chunks)
        latency_ms = (time.perf_counter() - started) * 1000

        expected = set(item.expected_sources)
        abstention_correct = answer.abstained != item.answerable
        if answer.abstained:
            validity = 1.0
        else:
            validity = 1.0 if answer.citations else 0.0
        row: dict[str, float] = {
            "recall@1": recall_at_k(chunks, expected, 1),
            "recall@3": recall_at_k(chunks, expected, 3),
            "recall@5": recall_at_k(chunks, expected, 5),
            "mrr": reciprocal_rank(chunks, expected),
            "ndcg@5": ndcg_at_k(chunks, expected, 5),
            "citation_validity": validity,
            "abstention_accuracy": 1.0 if abstention_correct else 0.0,
            "latency_ms": latency_ms,
        }
        return row

    async def run_config(
        self, dataset: list[GoldenQuestion], config: EvalConfig
    ) -> dict[str, float]:
        rows = [await self.evaluate_question(item, config) for item in dataset]
        return aggregate(rows)

    async def run(
        self, *, dataset_path: str, configs: list[str] | None = None
    ) -> tuple[uuid.UUID, dict]:
        dataset = load_golden_set(dataset_path)
        wanted = set(configs) if configs else {config.name for config in DEFAULT_CONFIGS}
        results = {}
        for config in DEFAULT_CONFIGS:
            if config.name in wanted:
                results[config.name] = await self.run_config(dataset, config)
        return uuid.uuid4(), results
