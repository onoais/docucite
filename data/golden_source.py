"""Golden QA set for the evaluation harness.

`expected_sources` holds the ids of the chunks that should be retrieved. Because
chunk ids are generated at ingestion time, `scripts/seed_demo.py` ingests the
sample corpus, then rewrites each entry's `expected_sources` with the ids of the
chunks whose text contains `expected_snippets` (the match key kept here).
"""

import json
from pathlib import Path

QUESTIONS = [
    {
        "question": "How long is the refund window?",
        "expected_snippets": ["refund window is 30 days"],
        "reference_answer": "30 days from purchase.",
        "answerable": True,
    },
    {
        "question": "What is the rollback procedure when a bad deploy happens?",
        "expected_snippets": ["roll back to the previous image tag"],
        "reference_answer": "Roll back to the previous image tag, then open an incident.",
        "answerable": True,
    },
    {
        "question": "Which vector index does the retrieval service use?",
        "expected_snippets": ["hnsw index over cosine distance"],
        "reference_answer": "An HNSW index over cosine distance in pgvector.",
        "answerable": True,
    },
    {
        "question": "Who owns the on-call rotation for the payments service?",
        "expected_snippets": ["payments on-call is owned by the platform team"],
        "reference_answer": "The platform team.",
        "answerable": True,
    },
    {
        "question": "How many business days does shipping take?",
        "expected_snippets": ["shipping takes 5 business days"],
        "reference_answer": "5 business days.",
        "answerable": True,
    },
    {
        "question": "What is the capital of France?",
        "expected_snippets": [],
        "reference_answer": "",
        "answerable": False,
    },
]


def build(path: str | Path, repetitions: int = 5) -> int:
    """Write the golden set, repeating each question to reach ~30 entries."""
    entries = []
    for repeat in range(repetitions):
        for item in QUESTIONS:
            entries.append(
                {
                    "question": item["question"]
                    if repeat == 0
                    else f"{item['question']} (v{repeat + 1})",
                    "expected_sources": [],
                    "expected_snippets": item["expected_snippets"],
                    "reference_answer": item["reference_answer"],
                    "answerable": item["answerable"],
                }
            )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return len(entries)


if __name__ == "__main__":  # pragma: no cover
    print(build("data/golden_qa.json"), "questions written")
