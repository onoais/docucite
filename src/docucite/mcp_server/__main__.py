"""MCP entrypoint: stdio for local agents, streamable HTTP for the compose stack."""

import os


def main() -> None:
    from fastmcp import FastMCP

    from docucite.mcp_server.bootstrap import build_tools
    from docucite.mcp_server.tools import register_tools

    mcp = FastMCP("docucite")
    register_tools(mcp, build_tools())

    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "http":
        mcp.run(
            transport="http",
            host=os.environ.get("MCP_HOST", "127.0.0.1"),
            port=int(os.environ.get("MCP_PORT", "8100")),
        )
    else:
        mcp.run()


if __name__ == "__main__":
    main()
