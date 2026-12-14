"""Ingest a file or a directory into DocuCite.

Usage: uv run python scripts/ingest_corpus.py data/corpus
"""

import asyncio
import mimetypes
import sys
from pathlib import Path

from docucite.application.bootstrap import build_dependencies
from docucite.config import get_settings


async def main(paths: list[str]) -> None:  # pragma: no cover - needs live services
    dependencies = await build_dependencies(get_settings())
    for raw in paths:
        path = Path(raw)
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file in files:
            mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            result = await dependencies.ingestion.ingest(
                file.read_bytes(), title=file.stem, source_name=file.name, mime=mime
            )
            state = "skipped (already ingested)" if result.skipped else f"{result.chunks} chunks"
            print(f"{file.name}: {state}")


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main(sys.argv[1:] or ["data/corpus"]))
