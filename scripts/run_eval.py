"""Run the evaluation harness and print a markdown comparison table.

Usage: uv run python scripts/run_eval.py [data/golden_qa.json]
"""

import asyncio
import sys

from docucite.application.bootstrap import build_dependencies
from docucite.application.metrics import compare_configs
from docucite.config import get_settings


async def main(dataset_path: str) -> None:  # pragma: no cover - needs live services
    dependencies = await build_dependencies(get_settings())
    _run_id, results = await dependencies.evaluator.run(dataset_path=dataset_path)
    print(compare_configs(results))


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "data/golden_qa.json"))
