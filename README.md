# DocuCite - Citation-grounded RAG Service

RAG service over your own PDF/DOCX/TXT corpus that answers questions **with verified
citations** - or abstains when the context is not there. Ships with hybrid retrieval,
an MCP server for AI agents, and an evaluation harness you can run to compare
retrieval strategies.

- **Hybrid retrieval**: pgvector cosine search + PostgreSQL full-text, fused with Reciprocal Rank Fusion (RRF)
- **Small-to-big chunking**: structure-aware parents (page/section) with overlapping token-window children
- **Citation verifier**: every LLM claim must cite a retrieved chunk *and* quote it verbatim, checked in code - the model is never trusted
- **Abstention**: low-relevance context yields "not enough information" instead of a hallucination
- **MCP tools**: `search_documents`, `get_document`, `answer_with_citations` over stdio or streamable HTTP
- **Evaluation harness**: Recall@k, MRR, nDCG@5, citation validity, abstention accuracy, latency p50/p95 across configs

## Architecture

```mermaid
flowchart LR
  subgraph Clients
    APIUser[REST client]
    Agent[AI Agent]
  end
  subgraph DocuCite
    API[FastAPI API]
    MCP[MCP Server]
    Ingest[Ingestion Pipeline]
    Retrieve[Hybrid Retrieval + RRF]
    Generate[Answer + Citation Verifier]
    Eval[Eval Harness]
  end
  PDF[PDF / DOCX / TXT] --> Ingest
  API --> Ingest
  API --> Retrieve
  MCP --> Retrieve
  Retrieve --> Generate
  Generate --> API
  Retrieve --> PG[(PostgreSQL + pgvector)]
  Ingest --> PG
  Retrieve --> Redis[(Redis embedding cache)]
  Eval --> Retrieve
  Eval --> Generate
```

The codebase follows a hexagonal (ports & adapters) layout:

```text
src/docucite/
├── domain/        entities + errors (no dependencies)
├── ports/         protocols (parser, embedder, llm, repositories)
├── adapters/      parsing (pdf/docx/text), llm (embeddings/chat), persistence (postgres)
├── application/   ingest, retrieve, answer, rerank, evaluate, metrics, bootstrap
├── chunking/      structure-aware small-to-big chunker
├── api/           FastAPI app, schemas, response envelope
└── mcp_server/    MCP tools + entrypoint
```

## Quick start

```bash
cp .env.example .env          # fill in EMBEDDING_* and CHAT_* endpoints
docker compose up --build    # postgres+pgvector, redis, api :8000, mcp :8100
```

Ingest the sample corpus and run the evaluation:

```bash
uv sync
uv run python scripts/seed_demo.py     # ingest data/corpus, resolve golden-set sources
uv run python scripts/run_eval.py      # prints the comparison table below
```

Query it:

```bash
curl -s -X POST localhost:8000/v1/query \
  -H 'content-type: application/json' \
  -d '{"question": "How long is the refund window?"}'
```

```json
{
  "success": true,
  "data": {
    "answer": "30 days from purchase.",
    "abstained": false,
    "citations": [
      {"chunk_id": "…", "document_title": "handbook", "page": 1,
       "snippet": "The refund window is 30 days from purchase."}
    ],
    "claims_total": 1,
    "claims_verified": 1
  }
}
```

## Evaluation

`data/golden_qa.json` holds 30 questions (mixed answerable / unanswerable). Each run
evaluates three configurations on the same set:

| Config | Retrieval | Rerank |
|---|---|---|
| `baseline` | vector only | no |
| `hybrid` | vector + full-text RRF | no |
| `hybrid_rerank` | vector + full-text RRF | LLM listwise |

Metrics: Recall@1/3/5, MRR, nDCG@5, citation validity, abstention accuracy, latency
p50/p95. Numbers depend on your embedding/LLM endpoint - run `scripts/run_eval.py`
with your `.env` to reproduce them locally.

## MCP configuration (Cursor)

`.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "docucite": {
      "command": "uv",
      "args": ["run", "python", "-m", "docucite.mcp_server"],
      "cwd": "D:/Sources/pf/docucite"
    }
  }
}
```

For the HTTP transport set `MCP_TRANSPORT=http` and point the client at
`http://localhost:8100/mcp`.

## Design decisions

See `docs/adr/`:

- [ADR 0001](docs/adr/0001-pgvector-over-dedicated-vector-db.md) - pgvector instead of a dedicated vector DB
- [ADR 0002](docs/adr/0002-rrf-over-weighted-scores.md) - RRF instead of weighted score fusion
- [ADR 0003](docs/adr/0003-code-side-citation-verification.md) - verify citations in code, not prompts
- [ADR 0004](docs/adr/0004-small-to-big-chunking.md) - small-to-big chunking

## Development

```bash
uv run pytest                       # unit + e2e (integration auto-skips without services)
uv run pytest -m integration        # needs postgres + redis (docker compose up postgres redis)
uv run ruff check . && uv run pyright
```

Coverage gate is 80% (CI enforces it). Integration tests run against real
PostgreSQL/pgvector and Redis.

## License

MIT - see [LICENSE](LICENSE).
