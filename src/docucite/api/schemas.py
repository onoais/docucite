from uuid import UUID

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    filters: dict[str, str] | None = None
    use_hybrid: bool = True
    rerank: bool = False


class CitationOut(BaseModel):
    chunk_id: UUID
    document_title: str
    page: int | None
    snippet: str


class RetrievedOut(BaseModel):
    chunk_id: UUID
    score: float
    rank: int
    page: int | None
    section_path: str


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[CitationOut]
    claims_total: int
    claims_verified: int
    retrieval: list[RetrievedOut]


class IngestResponse(BaseModel):
    document_id: UUID
    version_id: UUID
    chunks: int
    skipped: bool


class DocumentOut(BaseModel):
    id: UUID
    title: str
    source_name: str
    mime: str


class EvalRequest(BaseModel):
    dataset_path: str = "data/golden_qa.json"
    configs: list[str] = ["baseline", "hybrid", "hybrid_rerank"]


class EvalResponse(BaseModel):
    run_id: UUID
    results: dict


class HealthResponse(BaseModel):
    status: str
    postgres: bool
    redis: bool
