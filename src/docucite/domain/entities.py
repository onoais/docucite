import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class ParsedBlock:
    """A unit of text extracted from a source file, keeping its provenance."""

    text: str
    page: int | None
    section_path: str = ""


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    title: str
    source_name: str
    mime: str
    blocks: tuple[ParsedBlock, ...]


@dataclass(frozen=True, slots=True)
class Document:
    id: uuid.UUID
    title: str
    source_name: str
    mime: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class DocumentVersion:
    id: uuid.UUID
    document_id: uuid.UUID
    sha256: str
    version: int


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable child chunk. `parent_text` carries the small-to-big context."""

    id: uuid.UUID
    document_version_id: uuid.UUID
    ordinal: int
    parent_ordinal: int
    section_path: str
    page: int | None
    content: str
    token_count: int
    content_hash: str
    parent_text: str = ""
    document_title: str = ""


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int = 0


@dataclass(frozen=True, slots=True)
class Citation:
    chunk_id: uuid.UUID
    document_title: str
    page: int | None
    snippet: str


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    chunk_ids: tuple[uuid.UUID, ...]
    verified: bool = False


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    claims: tuple[Claim, ...]
    citations: tuple[Citation, ...]
    abstained: bool = False
