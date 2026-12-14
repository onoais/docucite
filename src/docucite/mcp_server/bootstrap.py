"""MCP process bootstrap: build dependencies once, expose tools."""

import asyncio

from docucite.application.bootstrap import build_dependencies
from docucite.config import get_settings
from docucite.mcp_server.tools import DocuCiteTools


def build_tools() -> DocuCiteTools:  # pragma: no cover - IO wiring
    async def _build() -> DocuCiteTools:
        dependencies = await build_dependencies(get_settings())
        return DocuCiteTools(dependencies.retriever, dependencies.answerer, dependencies.documents)

    return asyncio.run(_build())
