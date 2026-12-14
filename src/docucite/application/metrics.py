"""Retrieval and answer quality metrics used by the evaluation harness."""

import math

from docucite.domain.entities import RetrievedChunk


def recall_at_k(ranked: list[RetrievedChunk], expected_ids: set[str], k: int) -> float:
    """1.0 if any expected chunk appears in the top-k, else 0.0 (per question)."""
    if not expected_ids:
        return 1.0
    top = {str(item.chunk.id) for item in ranked[:k]}
    return 1.0 if top & expected_ids else 0.0


def reciprocal_rank(ranked: list[RetrievedChunk], expected_ids: set[str]) -> float:
    for position, item in enumerate(ranked, start=1):
        if str(item.chunk.id) in expected_ids:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: list[RetrievedChunk], expected_ids: set[str], k: int) -> float:
    """Binary-relevance nDCG@k with ideal ordering = all relevant items first."""
    gains = [1.0 if str(item.chunk.id) in expected_ids else 0.0 for item in ranked[:k]]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal_count = min(len(expected_ids), k)
    idcg = sum(1 / math.log2(index + 2) for index in range(ideal_count))
    return dcg / idcg if idcg else 1.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def mean(values) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def aggregate(per_question: list[dict[str, float]], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    """Average per-question metrics and report latency percentiles."""
    if not per_question:
        return {}
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"recall@{k}"] = mean(item[f"recall@{k}"] for item in per_question)
    metrics["mrr"] = mean(item["mrr"] for item in per_question)
    metrics["ndcg@5"] = mean(item["ndcg@5"] for item in per_question)
    metrics["citation_validity"] = mean(item["citation_validity"] for item in per_question)
    metrics["abstention_accuracy"] = mean(item["abstention_accuracy"] for item in per_question)
    metrics["latency_p50_ms"] = percentile([item["latency_ms"] for item in per_question], 0.5)
    metrics["latency_p95_ms"] = percentile([item["latency_ms"] for item in per_question], 0.95)
    return metrics


def compare_configs(results: dict[str, dict]) -> str:
    """Markdown table for the README, one row per metric, one column per config."""
    if not results:
        return ""
    configs = list(results)
    metric_names = list(results[configs[0]])
    lines = ["| Metric | " + " | ".join(configs) + " |", "|" + "---|" * (len(configs) + 1)]
    for metric in metric_names:
        cells = []
        for config in configs:
            value = results[config].get(metric)
            cells.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
