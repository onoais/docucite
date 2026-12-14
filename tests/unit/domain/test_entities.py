import uuid
from datetime import UTC, datetime

from docucite.domain.entities import (
    Answer,
    Chunk,
    Citation,
    Claim,
    ParsedBlock,
    RetrievedChunk,
)
from docucite.domain.errors import DocuCiteError, NotFound, ParseError


def test_document_defaults_timestamp() -> None:
    from docucite.domain.entities import Document

    doc = Document(id=uuid.uuid4(), title="Handbook", source_name="hb.pdf", mime="application/pdf")
    assert doc.created_at.tzinfo is not None
    assert doc.created_at <= datetime.now(UTC)


def test_parsed_block_keeps_provenance() -> None:
    block = ParsedBlock(text="hello", page=3, section_path="Intro > Goals")
    assert block.page == 3
    assert block.section_path == "Intro > Goals"


def test_entities_are_immutable() -> None:
    chunk = Chunk(
        id=uuid.uuid4(),
        document_version_id=uuid.uuid4(),
        ordinal=0,
        parent_ordinal=0,
        section_path="",
        page=1,
        content="text",
        token_count=1,
        content_hash="abc",
    )
    try:
        chunk.content = "mutated"  # type: ignore[misc]
    except AttributeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("Chunk should be frozen")


def test_retrieved_and_answer_value_objects() -> None:
    chunk = Chunk(
        id=uuid.uuid4(),
        document_version_id=uuid.uuid4(),
        ordinal=2,
        parent_ordinal=1,
        section_path="A",
        page=None,
        content="c",
        token_count=1,
        content_hash="h",
    )
    retrieved = RetrievedChunk(chunk=chunk, score=0.9, rank=1)
    citation = Citation(chunk_id=chunk.id, document_title="Doc", page=None, snippet="c")
    claim = Claim(text="fact", chunk_ids=(chunk.id,), verified=True)
    answer = Answer(text="ok", claims=(claim,), citations=(citation,), abstained=False)
    assert retrieved.score == 0.9
    assert answer.claims[0].verified
    assert not answer.abstained


def test_error_hierarchy() -> None:
    assert issubclass(NotFound, DocuCiteError)
    assert issubclass(ParseError, DocuCiteError)
    assert str(NotFound("missing")) == "missing"
