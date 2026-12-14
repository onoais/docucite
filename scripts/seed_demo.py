"""Seed the demo corpus and resolve golden-set expected sources.

Usage: uv run python scripts/seed_demo.py

1. Ingests every file in data/corpus.
2. For each golden question, finds chunks whose content contains one of the
   `expected_snippets` and writes their ids into `expected_sources`.
"""

import asyncio
import json
import mimetypes
from pathlib import Path

from docucite.application.bootstrap import build_dependencies
from docucite.config import get_settings

GOLDEN_PATH = Path("data/golden_qa.json")
CORPUS_DIR = Path("data/corpus")


async def main() -> None:  # pragma: no cover - needs live services
    dependencies = await build_dependencies(get_settings())
    for file in sorted(CORPUS_DIR.rglob("*")):
        if not file.is_file():
            continue
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if mime == "application/octet-stream" and file.suffix.lower() in {".md", ".txt"}:
            mime = "text/markdown" if file.suffix.lower() == ".md" else "text/plain"
        result = await dependencies.ingestion.ingest(
            file.read_bytes(), title=file.stem, source_name=file.name, mime=mime
        )
        print(f"ingested {file.name}: {result.chunks} chunks (skipped={result.skipped})")

    entries = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    async with dependencies.pool.acquire() as connection:
        for entry in entries:
            snippets = entry.get("expected_snippets", [])
            ids: list[str] = []
            for snippet in snippets:
                rows = await connection.fetch(
                    "SELECT id FROM chunks WHERE content ILIKE '%' || $1::text || '%'",
                    snippet,
                )
                ids.extend(str(row["id"]) for row in rows)
            entry["expected_sources"] = ids
    GOLDEN_PATH.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"updated {len(entries)} golden entries in {GOLDEN_PATH}")


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main())
