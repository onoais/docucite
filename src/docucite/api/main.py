"""FastAPI app exposing ingestion, query, eval and health endpoints."""

from dataclasses import asdict
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from docucite import __version__
from docucite.api.envelope import Envelope, register_error_handlers
from docucite.api.schemas import (
    CitationOut,
    DocumentOut,
    EvalRequest,
    EvalResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievedOut,
)
from docucite.domain.errors import NotFound


def create_app() -> FastAPI:
    app = FastAPI(title="DocuCite", version=__version__)
    register_error_handlers(app)

    @app.get("/health")
    async def health() -> Envelope[HealthResponse]:
        return Envelope(data=HealthResponse(status="ok", postgres=True, redis=True))

    @app.get("/ready", response_model=None)
    async def ready(request: Request) -> Envelope[HealthResponse] | JSONResponse:
        dependencies = getattr(request.app.state, "dependencies", None)
        postgres = await _ping_postgres(getattr(dependencies, "pool", None))
        redis = await _ping(getattr(dependencies, "redis", None))
        status = "ok" if postgres and redis else "degraded"
        body = HealthResponse(status=status, postgres=postgres, redis=redis)
        if status != "ok":
            return JSONResponse(status_code=503, content=Envelope(data=body).model_dump())
        return Envelope(data=body)

    @app.post("/v1/documents")
    async def ingest_document(
        request: Request,
        file: Annotated[UploadFile, File()],
        title: Annotated[str | None, Form()] = None,
    ) -> Envelope[IngestResponse]:
        data = await file.read()
        result = await request.app.state.dependencies.ingestion.ingest(
            data,
            title=title or (file.filename or "untitled"),
            source_name=file.filename or "upload",
            mime=file.content_type or "application/octet-stream",
        )
        return Envelope(
            data=IngestResponse(
                document_id=result.document_id,
                version_id=result.version_id,
                chunks=result.chunks,
                skipped=result.skipped,
            )
        )

    @app.get("/v1/documents")
    async def list_documents(request: Request) -> Envelope[list[DocumentOut]]:
        documents = await request.app.state.dependencies.documents.list_all()
        return Envelope(
            data=[
                DocumentOut(id=d.id, title=d.title, source_name=d.source_name, mime=d.mime)
                for d in documents
            ]
        )

    @app.get("/v1/documents/{document_id}")
    async def get_document(document_id: str, request: Request) -> Envelope[DocumentOut]:
        found = await request.app.state.dependencies.documents.find_by_id(document_id)
        if found is None:
            raise NotFound(f"document {document_id} not found")
        document, _versions = found
        return Envelope(
            data=DocumentOut(
                id=document.id,
                title=document.title,
                source_name=document.source_name,
                mime=document.mime,
            )
        )

    @app.post("/v1/query")
    async def query(body: QueryRequest, request: Request) -> Envelope[QueryResponse]:
        dependencies = request.app.state.dependencies
        retrieval = await dependencies.retriever.retrieve(
            body.question,
            top_k=body.top_k,
            filters=body.filters,
            use_hybrid=body.use_hybrid,
        )
        chunks = retrieval.chunks
        if body.rerank:
            chunks = await dependencies.reranker.rerank(body.question, chunks)
        answer = await dependencies.answerer.answer(body.question, chunks)
        return Envelope(
            data=QueryResponse(
                answer=answer.text,
                abstained=answer.abstained,
                citations=[CitationOut(**asdict(citation)) for citation in answer.citations],
                claims_total=len(answer.claims),
                claims_verified=sum(1 for claim in answer.claims if claim.verified),
                retrieval=[
                    RetrievedOut(
                        chunk_id=item.chunk.id,
                        score=round(item.score, 6),
                        rank=item.rank,
                        page=item.chunk.page,
                        section_path=item.chunk.section_path,
                    )
                    for item in chunks
                ],
            )
        )

    @app.post("/v1/eval/runs")
    async def run_eval(body: EvalRequest, request: Request) -> Envelope[EvalResponse]:
        dependencies = request.app.state.dependencies
        run_id, results = await dependencies.evaluator.run(
            dataset_path=body.dataset_path, configs=body.configs
        )
        return Envelope(data=EvalResponse(run_id=run_id, results=results))

    return app


async def _ping(resource: Any | None) -> bool:
    ping = getattr(resource, "ping", None)
    if ping is None:
        return False
    try:
        result = ping()
        if hasattr(result, "__await__"):
            await result
        return bool(result)
    except Exception:  # pragma: no cover - infrastructure failure
        return False


async def _ping_postgres(pool: Any | None) -> bool:
    if pool is None:
        return False
    try:
        async with pool.acquire() as connection:
            await connection.fetchval("SELECT 1")
        return True
    except Exception:  # pragma: no cover - infrastructure failure
        return False


app = create_app()
